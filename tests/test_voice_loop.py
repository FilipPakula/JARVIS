import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

import main
import tools


class FakeAudioStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        return False

    def read(self, frames):
        return next(self.chunks), False


class VoiceLoopTests(unittest.TestCase):
    def test_wait_for_wake_word_returns_when_model_score_reaches_threshold(self):
        model = Mock()
        model.predict.side_effect = [
            {"hey_jarvis": 0.2},
            {"hey_jarvis": tools.WAKE_THRESHOLD},
        ]
        chunks = [np.zeros((tools.BLOCK_SIZE, 1), dtype=np.int16) for _ in range(2)]

        with (
            patch.dict("os.environ", {"JARVIS_INPUT_DEVICE": "1"}),
            patch("tools.sd.InputStream", return_value=FakeAudioStream(chunks)) as input_stream,
        ):
            tools.wait_for_wake_word(model)

        self.assertEqual(2, model.predict.call_count)
        self.assertEqual(1, input_stream.call_args.kwargs["device"])

    def test_record_audio_stops_after_silence_and_returns_wav(self):
        speech = np.full((tools.BLOCK_SIZE, 1), 2000, dtype=np.int16)
        silence = np.zeros((tools.BLOCK_SIZE, 1), dtype=np.int16)
        stream = FakeAudioStream([speech] + [silence] * 12)

        with (
            patch.dict("os.environ", {"JARVIS_INPUT_DEVICE": "1"}),
            patch("tools.sd.InputStream", return_value=stream) as input_stream,
        ):
            audio_data = tools.record_audio()

        self.assertEqual(1, input_stream.call_args.kwargs["device"])
        with wave.open(io.BytesIO(audio_data), "rb") as wav_file:
            self.assertEqual(1, wav_file.getnchannels())
            self.assertEqual(tools.SAMPLE_RATE, wav_file.getframerate())
            self.assertEqual(tools.BLOCK_SIZE * 13, wav_file.getnframes())

    def test_end_conversation_returns_to_wake_word_listener(self):
        client = Mock()
        tool_call = SimpleNamespace(
            type="function_call",
            name="end_conversation",
            arguments="{}",
            call_id="call-1",
        )
        client.responses.create.side_effect = [
            SimpleNamespace(id="response-1", output=[tool_call], output_text=""),
            SimpleNamespace(id="response-2", output=[], output_text="Do zobaczenia."),
        ]
        wait_for_wake_word = Mock(side_effect=[None, None, KeyboardInterrupt])

        with (
            patch("main.OpenAI", return_value=client),
            patch("tools.load_tools", return_value=[]),
            patch("tools.load_wake_word_model", return_value=Mock()),
            patch("tools.wait_for_wake_word", wait_for_wake_word),
            patch("tools.transcribe_speech", side_effect=["Kończę rozmowę.", ""]),
            patch("tools.speak"),
        ):
            main.main()

        self.assertEqual(3, wait_for_wake_word.call_count)
        self.assertEqual("Kończę rozmowę.", client.responses.create.call_args_list[0].kwargs["input"])
        self.assertEqual(
            "function_call_output",
            client.responses.create.call_args_list[1].kwargs["input"][0]["type"],
        )

    def test_conversation_preserves_response_id_between_user_turns(self):
        client = Mock()
        end_call = SimpleNamespace(
            type="function_call",
            name="end_conversation",
            arguments="{}",
            call_id="call-1",
        )
        client.responses.create.side_effect = [
            SimpleNamespace(id="response-1", output=[], output_text="Pierwsza odpowiedź."),
            SimpleNamespace(id="response-2", output=[end_call], output_text=""),
            SimpleNamespace(id="response-3", output=[], output_text="Do zobaczenia."),
        ]

        with (
            patch("tools.transcribe_speech", return_value="Drugie pytanie."),
            patch("tools.speak"),
        ):
            tools.run_conversation(client, [], "Instrukcje", "Pierwsze pytanie.")

        self.assertEqual("response-1", client.responses.create.call_args_list[1].kwargs["previous_response_id"])


if __name__ == "__main__":
    unittest.main()