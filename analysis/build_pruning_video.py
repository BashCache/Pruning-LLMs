#!/usr/bin/env python3
"""Render the pruning lesson slides, synthesize narration, and assemble an MP4.

Run with the Pocket TTS virtual environment, for example::

  HF_HUB_OFFLINE=1 /path/to/pocket-tts/.venv/bin/python \
    analysis/build_pruning_video.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

import scipy.io.wavfile


HERE = Path(__file__).resolve().parent
DEFAULT_VOICE = Path("/home/vanshnawander/alonzoAI/pocket-tts/test_pretrained.wav")


def run(command: list[str], *, quiet: bool = False) -> None:
    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL if quiet else None,
        stderr=subprocess.DEVNULL if quiet else None,
    )


def duration(path: Path) -> float:
    value = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True)
    return float(value.strip())


def timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def subtitle_blocks(text: str, start: float, length: float) -> list[tuple[float, float, str]]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    weights = [max(10, len(sentence)) for sentence in sentences]
    total = sum(weights)
    cursor = start
    output = []
    for index, (sentence, weight) in enumerate(zip(sentences, weights)):
        span = length * weight / total
        end = start + length if index == len(sentences) - 1 else cursor + span
        output.append((cursor, end, sentence))
        cursor = end
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results" / "pruning_video")
    parser.add_argument("--voice", type=Path, default=DEFAULT_VOICE)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--skip-slides", action="store_true")
    args = parser.parse_args()

    scenes = json.loads((HERE / "pruning_video_narration.json").read_text())
    slides = (HERE / "pruning_video_slides.html").resolve()
    output = args.output_dir.resolve()
    frames, audio, clips = output / "frames", output / "audio", output / "clips"
    for directory in (output, frames, audio, clips):
        directory.mkdir(parents=True, exist_ok=True)

    if not args.skip_slides:
        for index in range(len(scenes)):
            target = frames / f"slide_{index + 1:02d}.png"
            run([
                "chromium", "--headless", "--no-sandbox", "--disable-gpu",
                "--hide-scrollbars", "--window-size=1920,1080", "--virtual-time-budget=800",
                f"--screenshot={target}", f"file://{slides}?slide={index}",
            ], quiet=True)
            print(f"rendered slide {index + 1}/{len(scenes)}", flush=True)

    if not args.skip_tts:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from pocket_tts import TTSModel

        model = TTSModel.load_model()
        voice_state = model.get_state_for_audio_prompt(str(args.voice.resolve()))
        for index, scene in enumerate(scenes):
            target = audio / f"scene_{index + 1:02d}.wav"
            samples = model.generate_audio(voice_state, scene["text"])
            scipy.io.wavfile.write(target, model.sample_rate, samples.detach().cpu().numpy())
            print(f"narrated scene {index + 1}/{len(scenes)}", flush=True)

    timeline, srt_rows, cursor = [], [], 0.0
    for index, scene in enumerate(scenes):
        wav = audio / f"scene_{index + 1:02d}.wav"
        png = frames / f"slide_{index + 1:02d}.png"
        if not wav.is_file() or not png.is_file():
            raise FileNotFoundError(f"missing scene asset: {wav} or {png}")
        audio_duration = duration(wav)
        clip_duration = audio_duration + 0.45
        clip = clips / f"scene_{index + 1:02d}.mp4"
        run([
            "ffmpeg", "-y", "-loop", "1", "-framerate", "30", "-i", str(png),
            "-i", str(wav), "-vf",
            "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
            "-t", f"{clip_duration:.3f}", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-ar", "24000", "-shortest", str(clip),
        ], quiet=True)
        srt_rows.extend(subtitle_blocks(scene["text"], cursor, audio_duration))
        timeline.append({
            "scene": index + 1, "title": scene["title"], "start_seconds": cursor,
            "audio_seconds": audio_duration, "clip_seconds": clip_duration,
        })
        cursor += clip_duration
        print(f"encoded scene {index + 1}/{len(scenes)}", flush=True)

    concat = output / "concat.txt"
    concat.write_text("".join(f"file '{(clips / f'scene_{i + 1:02d}.mp4').resolve()}'\n" for i in range(len(scenes))))
    uncaptioned = output / "pruning_lesson_uncaptioned.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-c", "copy", str(uncaptioned)], quiet=True)

    srt = output / "pruning_lesson.srt"
    srt.write_text("\n\n".join(
        f"{index}\n{timestamp(start)} --> {timestamp(end)}\n{text}"
        for index, (start, end, text) in enumerate(srt_rows, 1)
    ) + "\n")
    final = output / "pruning_lesson.mp4"
    subtitle_filter = (
        f"subtitles={srt}:force_style='FontName=DejaVu Sans,FontSize=18,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00121820,BorderStyle=1,"
        "Outline=2,Shadow=0,MarginV=24,Alignment=2'"
    )
    run([
        "ffmpeg", "-y", "-i", str(uncaptioned), "-vf", subtitle_filter,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "copy", str(final),
    ], quiet=True)

    (output / "timeline.json").write_text(json.dumps(timeline, indent=2) + "\n")
    transcript = ["# Understanding LLaDA pruning — video transcript", ""]
    for item, scene in zip(timeline, scenes):
        minute, second = divmod(math.floor(item["start_seconds"]), 60)
        transcript += [f"## {minute:02d}:{second:02d} — {scene['title']}", "", scene["text"], ""]
    (output / "TRANSCRIPT.md").write_text("\n".join(transcript))
    print(f"wrote {final} ({duration(final):.1f} seconds)")


if __name__ == "__main__":
    main()
