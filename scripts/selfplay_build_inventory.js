"use strict";
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const hash = bytes => crypto.createHash("sha256").update(bytes).digest("hex");
function files(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, {withFileTypes:true}).flatMap(e =>
    e.isDirectory() ? files(path.join(dir,e.name)) : e.isFile() ? [path.join(dir,e.name)] : []);
}
function compareBuild(rebuilt, existing, source, scopes) {
  const expected = new Map(files(rebuilt).filter(f => f.endsWith(".js")).map(f =>
    [path.relative(rebuilt,f).split(path.sep).join("/"), hash(fs.readFileSync(f))]));
  for (const f of files(path.join(source,"data")).filter(f => f.endsWith(".json")))
    expected.set(path.relative(source,f).split(path.sep).join("/"), hash(fs.readFileSync(f)));
  const copiedConfig=path.join(source,"config/config-example.js");
  if (fs.existsSync(copiedConfig)) expected.set("config/config-example.js", hash(fs.readFileSync(copiedConfig)));
  const actual = new Map(scopes.flatMap(s => files(path.join(existing,s)))
    .filter(f => f.endsWith(".js") || (f.startsWith(path.join(existing,"data")+path.sep) && f.endsWith(".json")))
    .map(f => [path.relative(existing,f).split(path.sep).join("/"), hash(fs.readFileSync(f))]));
  return [...new Set([...expected.keys(), ...actual.keys()])].sort().map(p => ({path:p,
    rebuilt_sha256:expected.get(p) || null, actual_sha256:actual.get(p) || null,
    equal:expected.has(p) && actual.has(p) && expected.get(p) === actual.get(p)}));
}
module.exports = {compareBuild};
