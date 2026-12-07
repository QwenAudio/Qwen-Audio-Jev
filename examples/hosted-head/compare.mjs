import { readFile } from "node:fs/promises";
import { basename } from "node:path";
import { Client, handle_file } from "@gradio/client";

const space = "https://funaudiollm-qwen-audio-jev.hf.space";
const samples = "https://huggingface.co/spaces/FunAudioLLM/qwen-audio-jev/resolve/b9528ed86387625a667e79d05f845dc800774138/examples/";
const usage = "node compare.mjs [head.zip recording.wav [second.wav]]";

async function exampleFile(path) {
  const response = await fetch(samples + path);
  if (!response.ok) throw new Error(`Could not download ${path} (HTTP ${response.status})`);
  return handle_file(new File([await response.blob()], basename(path)));
}

async function localFile(path) {
  return handle_file(new File([await readFile(path)], basename(path)));
}

async function main(args) {
  if (args.length === 1 && args[0] === "--help") {
    console.log(usage);
    return;
  }
  if (![0, 2, 3].includes(args.length)) throw new Error(usage);

  // With no arguments, compare the two heads on the published NISQA example.
  const [head, first, second] = args.length
    ? await Promise.all(args.map(localFile))
    : await Promise.all([exampleFile("portable/nisqa-live-score.zip"), exampleFile("quality/c02_f3.wav")]);

  const client = await Client.connect(space);
  try {
    const result = await client.predict("/compare_portable_head_json", {
      package: head,
      first,
      second: second ?? null,
    });
    console.log(JSON.stringify(result.data[0], null, 2));
  } finally {
    client.close();
  }
}

main(process.argv.slice(2)).catch(error => {
  console.error(error?.message ?? error);
  process.exitCode = 1;
});
