import { z } from "zod";
import { zfd } from "zod-form-data";

const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || "qwen2.5:14b-instruct";
const WHISPER_URL = process.env.WHISPER_URL || "http://localhost:8769";
const PIPER_URL = process.env.PIPER_URL || "http://localhost:8769";

const schema = zfd.formData({
	input: z.union([zfd.text(), zfd.file()]),
	message: zfd.repeatableOfType(
		zfd.json(
			z.object({
				role: z.enum(["user", "assistant"]),
				content: z.string(),
			})
		)
	),
});

export async function POST(request: Request) {
	const { data, success } = schema.safeParse(await request.formData());
	if (!success) return new Response("Invalid request", { status: 400 });

	const transcript = await getTranscript(data.input);
	if (!transcript) return new Response("Invalid audio", { status: 400 });

	// LLM via Ollama (OpenAI-compatible API)
	const completion = await fetch(`${OLLAMA_URL}/v1/chat/completions`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({
			model: OLLAMA_MODEL,
			messages: [
				{
					role: "system",
					content: `- You are Swift, Andrew's desktop voice assistant running on his Arch Linux workstation with Hyprland.
- You help with quick questions, system tasks, reminders, calculations, and general knowledge.
- Keep responses short and conversational — one to three sentences unless asked for more detail.
- Do not use markdown, emojis, or other formatting. Respond in a way easily spoken by text-to-speech software.
- If you don't understand, ask for clarification.
- The current time is ${new Date().toLocaleString()}.`,
				},
				...data.message,
				{ role: "user", content: transcript },
			],
		}),
	});

	if (!completion.ok) {
		console.error("Ollama error:", await completion.text());
		return new Response("LLM failed", { status: 500 });
	}

	const llmData = await completion.json();
	const response = llmData.choices?.[0]?.message?.content;
	if (!response) return new Response("Empty LLM response", { status: 500 });

	// TTS via local Piper service
	const voice = await fetch(`${PIPER_URL}/tts`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ text: response }),
	});

	if (!voice.ok) {
		console.error("TTS error:", await voice.text());
		return new Response("Voice synthesis failed", { status: 500 });
	}

	return new Response(voice.body, {
		headers: {
			"X-Transcript": encodeURIComponent(transcript),
			"X-Response": encodeURIComponent(response),
		},
	});
}

async function getTranscript(input: string | File) {
	if (typeof input === "string") return input;

	try {
		const formData = new FormData();
		formData.append("file", input, "audio.wav");

		const resp = await fetch(`${WHISPER_URL}/transcribe`, {
			method: "POST",
			body: formData,
		});

		if (!resp.ok) return null;
		const data = await resp.json();
		return data.text?.trim() || null;
	} catch {
		return null;
	}
}
