import { cpSync, mkdirSync, existsSync } from "node:fs";

const pairs = [
  ["node_modules/onnxruntime-web/dist", "public/ort"],
  ["node_modules/@huggingface/transformers/dist", "public/transformers"],
];

for (const [from, to] of pairs) {
  if (!existsSync(from)) { console.warn("⚠ introuvable :", from); continue; }
  mkdirSync(to, { recursive: true });
  cpSync(from, to, { recursive: true });
  console.log("✓", from, "→", to);
}