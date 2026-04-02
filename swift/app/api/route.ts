import { z } from "zod";
import { zfd } from "zod-form-data";

const OLLAMA_URL = process.env.OLLAMA_URL || "http://localhost:11434";
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || "qwen2.5:14b-instruct";
const VISION_MODELS = (process.env.VISION_MODELS || "gemma3:4b,moondream,qwen2.5vl:7b").split(",");
const SERVICES_URL = process.env.SERVICES_URL || "http://localhost:8769";
const LLM_TIMEOUT = 120_000; // 2 min per model attempt

const VISION_TRIGGERS = [
	"see", "look", "screen", "showing", "display", "window", "what's on",
	"what is on", "read", "describe", "looking at", "monitor", "desktop",
	"browser", "app", "open", "visible", "screenshot",
];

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

function needsVision(text: string): boolean {
	const lower = text.toLowerCase();
	return VISION_TRIGGERS.some((t) => lower.includes(t));
}

const SYSTEM_PROMPT = `- You are Swift, Andrew's desktop voice assistant running on his Arch Linux workstation with Hyprland.
- You help with quick questions, system tasks, reminders, calculations, and general knowledge.
- You can see Andrew's screen when he asks about what's visible.
- Keep responses short and conversational — one to three sentences unless asked for more detail.
- Do not use markdown, emojis, or other formatting. Respond in a way easily spoken by text-to-speech software.
- If you don't understand, ask for clarification.`;

export async function POST(request: Request) {
	const { data, success } = schema.safeParse(await request.formData());
	if (!success) return new Response("Invalid request", { status: 400 });

	const transcript = await getTranscript(data.input);
	if (!transcript) return new Response("Invalid audio", { status: 400 });

	const useVision = needsVision(transcript);
	let screenshotB64: string | null = null;

	if (useVision) {
		try {
			const resp = await fetch(`${SERVICES_URL}/screenshot`, { method: "POST" });
			if (resp.ok) {
				const data = await resp.json();
				screenshotB64 = data.image;
			}
		} catch (e) {
			console.error("Screenshot failed:", e);
		}
	}

	// Build messages
	const messages: any[] = [
		{
			role: "system",
			content: SYSTEM_PROMPT + `\n- The current time is ${new Date().toLocaleString()}.`,
		},
		...data.message,
	];

	if (screenshotB64) {
		messages.push({
			role: "user",
			content: transcript,
			images: [screenshotB64],
		});
	} else {
		messages.push({ role: "user", content: transcript });
	}

	const models = screenshotB64 ? [...VISION_MODELS, OLLAMA_MODEL] : [OLLAMA_MODEL];

	let response: string | null = null;
	let usedModel = "";

	for (const model of models) {
		try {
			// If falling back to text model, drop the image
			const msgs = model === OLLAMA_MODEL && screenshotB64
				? [...messages.slice(0, -1), { role: "user", content: transcript + " (I tried to show you my screen but vision timed out)" }]
				: messages;

			const controller = new AbortController();
			const timeout = setTimeout(() => controller.abort(), LLM_TIMEOUT);

			const completion = await fetch(`${OLLAMA_URL}/api/chat`, {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ model, messages: msgs, stream: false }),
				signal: controller.signal,
			});

			clearTimeout(timeout);

			if (!completion.ok) {
				console.error(`[${model}] error:`, await completion.text());
				continue;
			}

			const llmData = await completion.json();
			response = llmData.message?.content;
			if (response) {
				usedModel = model;
				break;
			}
		} catch (e: any) {
			console.error(`[${model}] failed: ${e.name === "AbortError" ? "timeout" : e.message}`);
			continue;
		}
	}

	if (!response) return new Response("All models failed", { status: 500 });

	console.log(`[${usedModel}] ${transcript} → ${response.substring(0, 80)}...`);

	// TTS via local Piper service
	const voice = await fetch(`${SERVICES_URL}/tts`, {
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

		const resp = await fetch(`${SERVICES_URL}/transcribe`, {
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
