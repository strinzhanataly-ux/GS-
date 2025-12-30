#!/usr/bin/env python3
# -*- coding: utf-8 -*-
__version__ = (1, 0, 0)

"""
GS module — голосовые сообщения -> текст (.gs) (Telethon, без Whisper, только русский)

Изменения по сравнению с предыдущей версией:
- Убраны проблемы с появлением сырых HTML-тегов внутри распознанного текста:
  распознанный текст очищается от любых HTML-тэгов, затем экранируется.
- Заголовок результата изменён на:
  "<emoji document_id=5454359387881620533>😶</emoji> Распознанный текст"
- Сообщение формируется как безопасный HTML: тэги <b> в коде используются для оформления,
  но любые HTML-тэги из результата распознавания удаляются до вставки.
- Модуль ждёт Telethon client в client_ready и использует только speech_recognition + ffmpeg.
"""

import re
import os
import tempfile
import asyncio
import shutil
import subprocess
from typing import Optional
import logging

from .. import loader, utils

logger = logging.getLogger(__name__)

# Попытка импортировать speech_recognition (обязательно для работы без Whisper)
try:
    import speech_recognition as sr  # type: ignore
except Exception:
    sr = None


@loader.tds
class GS(loader.Module):
    strings = {
        "name": "GS",
        "usage": "Использование: ответьте (.gs) на голосовое сообщение (voice/ogg или audio).",
        "no_reply": "Нужно ответить на голосовое/аудио сообщение командой .gs (reply).",
        "processing": "<emoji document_id=5384495727562989608>✅</emoji> Распознаю текст",
        "no_audio_found": "Не удалось найти аудиоконтент в ответном сообщении.",
        "ffmpeg_missing": "Ошибка: ffmpeg не найден. Установите ffmpeg и убедитесь, что он в PATH.",
        "sr_missing": "Модуль speech_recognition не установлен. Установите пакет: pip install SpeechRecognition",
        "error": "Ошибка: {}",
        # Новый требуемый заголовок (эмодзи + текст). В шаблоне далее текст будет экранирован.
        "result_prefix": "<emoji document_id=5454359387881620533>😶</emoji> Распознанный текст\n\n<b>{}</b>",
        "result_empty": "Распознавание выполнено, но текст пустой или не распознан.",
        "too_large": "Файл слишком большой для обработки (>{} MB).",
    }

    # Максимальный размер для обработки (в байтах) — чтобы предотвратить загрузку огромных файлов
    MAX_PROCESS_SIZE = 100 * 1024 * 1024  # 100 MB

    # Жёстко фиксируем русский язык для распознавания
    FORCED_LANGUAGE = "ru-RU"

    def __init__(self):
        super().__init__()
        self._client = None

    async def client_ready(self, client, db):
        """
        Ожидается передача Telethon client сюда (db игнорируется).
        """
        self._client = client

    async def _download_reply_media(self, reply_msg, target_dir: str) -> Optional[str]:
        """
        Скачивает медиа из reply_msg в target_dir и возвращает путь к файлу.
        Возвращает None если медиа не найдено.
        """
        if not reply_msg:
            return None

        has_media = getattr(reply_msg, "media", None) is not None
        if not has_media:
            return None

        out_name = os.path.join(target_dir, "voice_input")
        try:
            path = await self._client.download_media(reply_msg, file=out_name)
            return path
        except Exception:
            try:
                path = await self._client.download_media(reply_msg)
                return path
            except Exception:
                logger.exception("Failed to download media")
                return None

    def _ensure_ffmpeg(self) -> bool:
        """
        Проверяет наличие ffmpeg в PATH.
        """
        try:
            subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return True
        except Exception:
            return False

    def _convert_to_wav(self, input_path: str, output_path: str) -> None:
        """
        Конвертирует входной аудиофайл в WAV 16k mono с помощью ffmpeg.
        Бросает исключение при ошибке.
        """
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-vn",
            output_path,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    def _transcribe_with_sr_google(self, wav_path: str, language: Optional[str] = None) -> str:
        """
        Транскрипция через speech_recognition + Google Web Speech API.
        Язык фиксируется как russian (ru-RU) по FORCED_LANGUAGE.
        """
        if sr is None:
            raise RuntimeError(self.strings["sr_missing"])
        r = sr.Recognizer()
        with sr.AudioFile(wav_path) as src:
            audio = r.record(src)

        # Принудительно русский
        lang = self.FORCED_LANGUAGE

        try:
            return r.recognize_google(audio, language=lang)
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e:
            raise RuntimeError(f"Google Speech API error: {e}")

    async def _run_recognition(self, input_file: str) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._blocking_recognize, input_file)

    def _blocking_recognize(self, media_path: str) -> str:
        try:
            size = os.path.getsize(media_path)
            if size and size > self.MAX_PROCESS_SIZE:
                max_mb = int(self.MAX_PROCESS_SIZE / (1024 * 1024))
                raise RuntimeError(self.strings["too_large"].format(max_mb))
        except Exception:
            pass

        if not self._ensure_ffmpeg():
            raise RuntimeError(self.strings["ffmpeg_missing"])

        tmpdir = tempfile.mkdtemp(prefix="gs_")
        wav_path = os.path.join(tmpdir, "input.wav")
        try:
            self._convert_to_wav(media_path, wav_path)

            # Используем только speech_recognition (Whisper удалён),
            # и принудительно русский язык внутри вызова
            return self._transcribe_with_sr_google(wav_path)
        finally:
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass

    def _clean_recognized_text(self, text: str) -> str:
        """
        Убирает любые HTML-тэги из распознанного текста и нормализует пробелы.
        Затем вызывающий код должен экранировать результат перед вставкой в HTML.
        Это предотвращает появление сырых '<b>' и т.п. в видимом тексте.
        """
        if not text:
            return ""
        # Удаляем HTML-тэги
        cleaned = re.sub(r"<[^>]+>", "", text)
        # Нормализуем пробелы (несколько пробелов -> один, убираем пробелы вокруг переносов)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @loader.command(ru_doc="Распознаёт голосовое сообщение (reply) — .gs")
    async def gs(self, message):
        """
        .gs — трансформация голосового сообщения в текст.
        Нужно ответить командой на голосовое/аудио сообщение.
        """
        try:
            reply = await message.get_reply_message()
            if not reply:
                await utils.answer(message, self.strings["no_reply"])
                return

            # отправим сообщение-статус в виде цитаты (HTML). Здесь строка processing уже содержит emoji-тэг.
            try:
                chat = getattr(message, "chat_id", None) or getattr(message, "peer_id", None) or getattr(message, "chat", None)
                status_msg = await self._client.send_message(chat, self._wrap_blockquote(self.strings["processing"]), parse_mode="html")
            except Exception:
                try:
                    status_msg = await message.reply(self._wrap_blockquote(self.strings["processing"]), parse_mode="html")
                except Exception:
                    status_msg = None

            tmpdir_obj = tempfile.TemporaryDirectory(prefix="gs_dl_")
            tmpdir = tmpdir_obj.name
            media_path = None
            try:
                media_path = await self._download_reply_media(reply, tmpdir)
            except Exception:
                logger.exception("Download error")
                media_path = None

            if not media_path:
                try:
                    if status_msg:
                        await status_msg.delete()
                except Exception:
                    pass
                await utils.answer(message, self.strings["no_audio_found"])
                try:
                    tmpdir_obj.cleanup()
                except Exception:
                    pass
                return

            # Запуск распознавания в executor
            try:
                text = await self._run_recognition(media_path)
            except Exception as e:
                err_text = str(e)
                try:
                    if status_msg:
                        await status_msg.edit(self._wrap_blockquote(self.strings["error"].format(utils.escape_html(err_text))), parse_mode="html")
                    else:
                        await utils.answer(message, self._wrap_blockquote(self.strings["error"].format(utils.escape_html(err_text))), parse_mode="html")
                except Exception:
                    logger.exception("Failed to send error message")
                try:
                    tmpdir_obj.cleanup()
                except Exception:
                    pass
                return

            final = text.strip() if isinstance(text, str) else ""
            if not final:
                out_text = self._wrap_blockquote(utils.escape_html(self.strings["result_empty"]))
            else:
                # Сначала удаляем любые HTML-тэги, затем экранируем и вставляем в шаблон с нужным emoji-заголовком.
                cleaned = self._clean_recognized_text(final)
                escaped = utils.escape_html(cleaned)
                filled = self.strings["result_prefix"].format(escaped)
                # filled уже содержит безопасный HTML (emoji-тэг + <b> с экранированным текстом)
                out_text = self._wrap_blockquote(filled)

            try:
                if status_msg:
                    await status_msg.edit(out_text, parse_mode="html")
                else:
                    await utils.answer(message, out_text, parse_mode="html")
            except Exception:
                try:
                    await utils.answer(message, out_text, parse_mode="html")
                except Exception:
                    logger.exception("Failed to send final transcription")

            try:
                tmpdir_obj.cleanup()
            except Exception:
                pass

        except Exception as e:
            logger.exception("Unhandled error in .gs command")
            try:
                await utils.answer(message, self.strings["error"].format(str(e)))
            except Exception:
                pass

    # ----------------- Вспомогательное форматирование -----------------
    EMOJI_TAG_RE = re.compile(r"(<emoji[^>]*>.*?</emoji>)", re.DOTALL | re.IGNORECASE)

    def _escape_preserve_emoji(self, text: str) -> str:
        """
        Утилита: экранирует текст, но сохраняет тэги <emoji ...>...</emoji> без изменений.
        Используется для входных строк, которые не должны содержать других HTML-тэгов.
        """
        if not text:
            return ""
        parts = []
        placeholders = {}
        idx = 0

        def _ph():
            nonlocal idx
            ph = f"__EMOJI_PH_{idx}__"
            idx += 1
            return ph

        last = 0
        for m in self.EMOJI_TAG_RE.finditer(text):
            start, end = m.span()
            before = text[last:start]
            if before:
                parts.append(utils.escape_html(before))
            ph = _ph()
            placeholders[ph] = m.group(1)
            parts.append(ph)
            last = end
        tail = text[last:]
        if tail:
            parts.append(utils.escape_html(tail))
        joined = "".join(parts)
        for k, v in placeholders.items():
            joined = joined.replace(k, v)
        return joined

    def _wrap_blockquote(self, raw_html: str) -> str:
        """
        Оборачивает переданный HTML в <blockquote>...</blockquote> без дополнительного экранирования.
        Вызовщик обязан передать безопасный HTML: любые пользовательские данные внутри raw_html
        уже должны быть экранированы (utils.escape_html), а emoji-тэги допустимы.
        """
        # Чтобы сохранить emoji-тэги корректными, применяем _escape_preserve_emoji только к тому
        # что может содержать текст без HTML (например, status messages).
        # Но здесь raw_html уже формируется безопасно (с экранированным текстом), поэтому просто оборачиваем.
        return f"<blockquote>{raw_html}</blockquote>"