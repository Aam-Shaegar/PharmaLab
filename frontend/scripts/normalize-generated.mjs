import { readFile, writeFile } from "node:fs/promises";
import { URL } from "node:url";

const file = new URL("../src/api/generated.ts", import.meta.url);
const content = await readFile(file, "utf8");
await writeFile(file, content.replace(/\/\*\*[\s\S]*?\*\/\s*/g, ""));
