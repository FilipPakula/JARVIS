import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import main
import tools


class MainLoopTests(unittest.TestCase):
    def test_speak_synthesizes_and_plays_response_audio(self):
        client = Mock()
        client.audio.speech.create.return_value = SimpleNamespace(content=b"audio")
        audio_data = object()

        with (
            patch("tools.OpenAI", return_value=client),
            patch("tools.sf.read", return_value=(audio_data, 24000)) as read_audio,
            patch("tools.sd.play") as play_audio,
            patch("tools.sd.wait") as wait_for_playback,
        ):
            tools.speak("Cześć Jarvis.")

        client.audio.speech.create.assert_called_once_with(
            model="tts-1",
            voice="onyx",
            input="Cześć Jarvis.",
        )
        self.assertEqual(b"audio", read_audio.call_args.args[0].getvalue())
        play_audio.assert_called_once_with(audio_data, 24000)
        wait_for_playback.assert_called_once_with()

    def test_end_conversation_starts_next_prompt_without_previous_context(self):
        client = Mock()
        tool_call = SimpleNamespace(
            type="function_call",
            name="end_conversation",
            arguments="{}",
            call_id="call-1",
        )
        client.responses.create.side_effect = [
            SimpleNamespace(id="response-1", output=[], output_text="Pierwsza odpowiedź."),
            SimpleNamespace(id="response-2", output=[tool_call], output_text=""),
            SimpleNamespace(id="response-3", output=[], output_text="Do zobaczenia."),
            SimpleNamespace(id="response-4", output=[], output_text="Nowa rozmowa."),
        ]

        with (
            patch("main.OpenAI", return_value=client),
            patch("tools.load_tools", return_value=[]),
            patch(
                "builtins.input",
                side_effect=["Pierwsze pytanie", "Kończymy", "Nowe pytanie", "koniec"],
            ),
            patch("builtins.print") as print_output,
            patch("tools.speak") as speak,
        ):
            main.main()

        self.assertEqual(4, client.responses.create.call_count)
        self.assertEqual("Pierwsze pytanie", client.responses.create.call_args_list[0].kwargs["input"])
        self.assertEqual("response-1", client.responses.create.call_args_list[1].kwargs["previous_response_id"])
        self.assertEqual(
            "function_call_output",
            client.responses.create.call_args_list[2].kwargs["input"][0]["type"],
        )
        self.assertNotIn("previous_response_id", client.responses.create.call_args_list[3].kwargs)
        self.assertEqual(["Pierwsza odpowiedź.", "Do zobaczenia.", "Nowa rozmowa."], [
            call.args[0] for call in print_output.call_args_list
        ])
        self.assertEqual(
            ["Pierwsza odpowiedź.", "Do zobaczenia.", "Nowa rozmowa."],
            [call.args[0] for call in speak.call_args_list],
        )


if __name__ == "__main__":
    unittest.main()