#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_once_action.py
功能：只负责语音采集与语音识别，不再调用 DeepSeek，也不再生成动作序列。

主程序调用：
    from speech.asr_once_action import listen_and_transcribe_once
    user_demand = listen_and_transcribe_once()

目录要求：
    Tea/
    ├── main.py
    └── speech/
        ├── asr_once_action.py
        └── model/
"""

import json
import queue
import re
import sys
import time
from collections import deque
from pathlib import Path

import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "model")

# TAKSTAR MS-580USB 麦克风配置
# 如果再次出现 Not an input device，需要重新查设备编号后修改这里。
DEVICE_ID = 1
SAMPLE_RATE = 48000
BLOCK_SIZE = 4000

# 语音采集参数
MIN_SPEECH_TIME = 0.45
MAX_RECORD_TIME = 8.0
END_SILENCE_TIME = 0.9
PRE_ROLL_CHUNKS = 5

audio_queue = queue.Queue()
GLOBAL_NOISE_FLOOR = 300


def callback(indata, frames, time_info, status):
    if status:
        print(f"麦克风状态提示：{status}", file=sys.stderr)
    audio_queue.put(bytes(indata))


def rms_level(audio_bytes):
    if not audio_bytes:
        return 0

    count = len(audio_bytes) // 2
    if count == 0:
        return 0

    total = 0
    for i in range(0, len(audio_bytes) - 1, 2):
        sample = int.from_bytes(
            audio_bytes[i:i + 2],
            byteorder="little",
            signed=True
        )
        total += sample * sample

    return int((total / count) ** 0.5)


def normalize_asr_text(text):
    """
    只做语音识别文本清洗和常见错字修正。
    注意：这里不做动作解析，不调用 LLM。
    """
    text = text.strip()
    text = re.sub(r"\s+", "", text)

    replace_map = {
        "，": "",
        "。": "",
        ",": "",
        ".": "",
        "、": "",
        "？": "",
        "?": "",
        "！": "",
        "!": "",
        "：": "",
        ":": "",

        "茶被": "茶杯",
        "被子": "杯子",
        "到茶": "倒茶",
        "到水": "倒水",
        "道茶": "倒茶",
        "导茶": "倒茶",
        "少到": "少倒",
        "多到": "多倒",

        "一倍": "一杯",
        "两倍": "两杯",
        "二倍": "两杯",
        "三倍": "三杯",
        "四倍": "四杯",
        "俩杯": "两杯",
        "二杯": "两杯",

        "左面": "左边",
        "右面": "右边",
        "左侧": "左边",
        "右侧": "右边",
        "最左侧": "最左边",
        "最右侧": "最右边",
    }

    for old, new in replace_map.items():
        text = text.replace(old, new)

    return text


def calibrate_noise(seconds=2.0):
    print("请保持安静，正在适应当前环境噪声...")

    levels = []
    start = time.time()

    while time.time() - start < seconds:
        try:
            data = audio_queue.get(timeout=0.2)
            levels.append(rms_level(data))
        except queue.Empty:
            pass

    if not levels:
        return 300

    levels.sort()
    median = levels[len(levels) // 2]
    noise_floor = max(median, 250)

    print(f"环境噪声基准：{noise_floor}")
    return noise_floor


def record_one_sentence(noise_floor):
    start_threshold = max(int(noise_floor * 3.2), 600)
    end_threshold = max(int(noise_floor * 2.0), 420)

    pre_buffer = deque(maxlen=PRE_ROLL_CHUNKS)
    frames = []

    started = False
    speech_start_time = None
    last_voice_time = None
    record_start_time = None

    while True:
        data = audio_queue.get()
        level = rms_level(data)
        now = time.time()

        if not started:
            pre_buffer.append(data)

            if level >= start_threshold:
                started = True
                speech_start_time = now
                last_voice_time = now
                record_start_time = now
                frames.extend(list(pre_buffer))
                print("正在聆听你的需求...")
            continue

        frames.append(data)

        if level >= end_threshold:
            last_voice_time = now

        record_time = now - record_start_time
        speech_time = now - speech_start_time
        silence_time = now - last_voice_time

        if record_time >= MAX_RECORD_TIME:
            break

        if speech_time >= MIN_SPEECH_TIME and silence_time >= END_SILENCE_TIME:
            break

    return b"".join(frames)


def transcribe_once(model):
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    recognizer.SetWords(True)

    while True:
        audio_data = record_one_sentence(noise_floor=GLOBAL_NOISE_FLOOR)

        recognizer.Reset()
        recognizer.AcceptWaveform(audio_data)

        result = json.loads(recognizer.Result())
        recognized_text = normalize_asr_text(result.get("text", ""))

        if not recognized_text:
            print("没有听清楚，请再说一遍。\n")
            continue

        return recognized_text


def clear_audio_queue():
    """清空旧音频缓存，避免上一轮残留数据影响识别。"""
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


def listen_and_transcribe_once():
    """
    给主程序调用的函数。
    只返回识别到的用户语音文本，不调用 DeepSeek，不返回动作序列。
    """
    global GLOBAL_NOISE_FLOOR

    SetLogLevel(-1)

    print("正在初始化 TAKSTAR 麦克风...")

    device_info = sd.query_devices(DEVICE_ID, "input")
    print(f"当前麦克风：{device_info['name']}")
    print(f"采样率：{SAMPLE_RATE}")

    print("正在加载语音识别模型...")
    model = Model(MODEL_PATH)

    clear_audio_queue()

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        device=DEVICE_ID,
        dtype="int16",
        channels=1,
        callback=callback,
    ):
        GLOBAL_NOISE_FLOOR = calibrate_noise()
        print("环境适应完成，可以开始说话。\n")

        recognized_text = transcribe_once(model)

    print("识别到的语音内容：")
    print(recognized_text)

    return recognized_text


def main():
    try:
        print("\n请说出茶艺机器人的任务需求。\n")
        recognized_text = listen_and_transcribe_once()
        print("\n最终返回给主程序的用户需求文本：")
        print(recognized_text)

    except KeyboardInterrupt:
        print("\n程序已结束。")

    except Exception as e:
        print("\n语音识别模块运行出错：")
        print(e)
        print("\n请检查：")
        print("1. TAKSTAR 麦克风编号 DEVICE_ID 是否正确")
        print("2. speech/model 文件夹是否存在")
        print("3. Vosk 是否安装成功")
        print("4. 麦克风是否被系统占用")


if __name__ == "__main__":
    main()
