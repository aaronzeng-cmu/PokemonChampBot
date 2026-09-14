#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");
const childProcess = require("child_process");

function parseArgs(argv) {
  const result = {};
  for (let index = 2; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key || !key.startsWith("--") || value === undefined) {
      throw new Error(`Invalid argument near ${key || "<end>"}`);
    }
    result[key.slice(2)] = value;
  }
  return result;
}

function main() {
  const args = parseArgs(process.argv);
  const manifestPath = path.resolve(args.manifest);
  const showdownRoot = path.resolve(args["showdown-root"]);
  const format = args.format;
  const { Teams, TeamValidator } = require(path.join(showdownRoot, "dist", "sim"));
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  const corpusRoot = path.dirname(manifestPath);
  const results = [];

  for (const entry of manifest.teams || []) {
    const teamPath = path.resolve(corpusRoot, entry.file);
    const text = fs.readFileSync(teamPath, "utf8");
    const team = Teams.import(text);
    let problems = null;
    if (!team || team.length !== 6) {
      problems = [`Expected 6 imported sets, got ${team ? team.length : 0}`];
    } else {
      problems = TeamValidator.get(format).validateTeam(team);
    }
    results.push({
      team_id: entry.team_id,
      file: entry.file,
      passed: !problems || problems.length === 0,
      problems: problems || [],
    });
  }

  let commit = null;
  try {
    commit = childProcess.execFileSync(
      "git",
      ["-c", `safe.directory=${showdownRoot}`, "rev-parse", "HEAD"],
      {
        cwd: showdownRoot,
        encoding: "utf8",
      },
    ).trim();
  } catch (_error) {
    commit = null;
  }
  const passedCount = results.filter((row) => row.passed).length;
  const report = {
    schema_version: 1,
    generated_at: new Date().toISOString(),
    format,
    showdown_root: showdownRoot,
    showdown_commit: commit,
    team_count: results.length,
    passed_count: passedCount,
    failed_count: results.length - passedCount,
    passed: passedCount === results.length && results.length > 0,
    results,
  };
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  process.exitCode = report.passed ? 0 : 2;
}

main();
