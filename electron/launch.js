"use strict";

const { spawn } = require("child_process");
const path = require("path");

const args = process.argv.slice(2);
const env = { ...process.env };
if (args.includes("--dummy")) {
  env.SMARTCULL_DUMMY = "1";
}

const electronBin = require("electron");
const child = spawn(electronBin, ["."], {
  cwd: path.resolve(__dirname, ".."),
  env,
  stdio: "inherit",
});

child.on("exit", (code, signal) => {
  if (signal) process.kill(process.pid, signal);
  process.exit(code ?? 0);
});
