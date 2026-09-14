/* Passive memory reader for inspected metadata-v31 / 64-bit class layout.
 * Uses reads and scans only: no NativeFunction calls, hooks, or memory writes.
 * Class/FieldInfo layout: Unity 6000.0 il2cpp-class-internals.h; every field
 * name, parent pointer, and self pointer is corroborated before dereferencing.
 */
"use strict";
(() => {
    let sequence = 0, stopped = false;
    function emit(kind, payload = {}) {
        if (stopped) return;
        if (sequence >= READER_CONFIG.maxEvents) {
            stopped = true;
            send({sequence: ++sequence, kind: "overflow", deviceWallMs: Date.now()});
            return;
        }
        send({sequence: ++sequence, kind, deviceWallMs: Date.now(), ...payload});
    }
    function fail(error) { emit("error", {message: String(error)}); stopped = true; }
    function cstring(address, maximum = 128) {
        const bytes = new Uint8Array(address.readByteArray(maximum));
        const end = bytes.indexOf(0);
        if (end < 0) throw new Error("Unterminated metadata identifier");
        return String.fromCharCode(...bytes.subarray(0, end));
    }
    function pointerPattern(pointer) {
        const hex = pointer.toString().slice(2).padStart(16, "0");
        return hex.match(/../g).reverse().join(" ");
    }
    const started = Date.now();
    const maxBytes = 4 * 1024 * 1024 * 1024;
    let eligibleBytes = 0;
    function scan(patterns, callback, complete) {
        const scanStarted = Date.now();
        const chunks = [];
        eligibleBytes = 0;
        for (const range of Process.enumerateRanges({protection: "rw-", coalesce: false})) {
            if (range.file) continue;
            for (let offset = 0; offset < range.size; offset += 1024 * 1024) {
                const size = Math.min(1024 * 1024, range.size - offset);
                eligibleBytes += size;
                if (eligibleBytes > maxBytes) { fail("Anonymous writable memory exceeds the 4 GiB scan limit"); return; }
                chunks.push({base: range.base.add(offset), size});
            }
        }
        let index = 0, failures = 0;
        function step() {
            if (stopped) return;
            const deadlineMs = ["memory-hud", "memory-battle"].includes(READER_CONFIG.mode) ? 45000 : 15000;
            if (Date.now() - scanStarted > deadlineMs) { fail("Scan deadline exceeded"); return; }
            if (index === chunks.length) {
                emit("scan_complete", {patterns: patterns.length, scannedBytes: eligibleBytes, failures,
                    elapsedMs: Date.now() - scanStarted});
                complete(); return;
            }
            const chunk = chunks[index++];
            for (const pattern of patterns) {
                try {
                    for (const match of Memory.scanSync(chunk.base, chunk.size, pattern.bytes)) {
                        callback(pattern, match.address);
                    }
                } catch (_) { failures++; }
            }
            setImmediate(step);
        }
        step();
    }
    try {
        if (Process.pointerSize !== 8) throw new Error("Only the inspected 64-bit layout is supported");
        const mappings = File.readAllText("/proc/self/maps").split("\n")
            .filter(line => line.endsWith("/jp.pokemon.pokemonchampions/files/il2cpp/Metadata/global-metadata.dat"));
        if (mappings.length !== 1) throw new Error("Metadata mapping must be unambiguous");
        const metadataBase = ptr("0x" + mappings[0].split("-")[0]);
        if (metadataBase.readU32() !== 0xfab11baf || metadataBase.add(4).readU32() !== 31)
            throw new Error("Runtime metadata header differs from the inspected file");
        if (Checksum.compute("sha256", metadataBase.readByteArray(READER_CONFIG.metadata.size)) !== READER_CONFIG.metadata.sha256)
            throw new Error("Runtime metadata checksum differs from the inspected file");
        emit("metadata", {sha256: READER_CONFIG.metadata.sha256, layout: "Unity6000_64bit_candidate", eligibleBytes});
        const signals = READER_CONFIG.mode === "memory-signals";
        const battle = READER_CONFIG.mode === "memory-battle";
        const hud = READER_CONFIG.mode === "memory-hud" || battle;
        const targets = READER_CONFIG.metadata.types.filter(t => hud ?
            (t.namespace === "PKB.MessageStudio" && ["MSText", "MSTextInspector", "MSTextInspectorBase"].includes(t.name)) ||
            (t.namespace === "PKB.Battle.UserInterface" && ["BattleUIHub", "HeadUpDisplayManager",
                "HeadUpDisplayItem", "HeadUpItemBase", "BattleCanvasBase", "BattleInfomationManager",
                "BattleInfomationPoke", "BattleInfomationType"].includes(t.name)) ||
            (t.namespace === "UI.CommonScripts" && t.name === "PokeTypeIcon") ||
            (t.namespace === "TMPro" && ["TMP_Text", "TextMeshProUGUI"].includes(t.name)) ||
            (t.namespace === "System" && t.name === "String") : signals ?
            t.namespace === "PKB.Battle.UserInterface" && ["BattleUIHub", "BattleCanvasBase",
                "BattleTopManager", "BattleMoveBtnManager", "BattleUIAnimSequencerModule"].includes(t.name) :
            (t.namespace === "TMPro" && ["TMP_Text", "TextMeshProUGUI"].includes(t.name)) ||
            (t.namespace === "System" && t.name === "String"));
        const classes = new Map();
        const patterns = targets.map(t => ({type: t,
            bytes: pointerPattern(metadataBase.add(t.nameFileOffset)) + " " +
                pointerPattern(metadataBase.add(t.namespaceFileOffset))}));
        scan(patterns, (pattern, address) => {
            const klass = address.sub(16);
            if (!klass.add(120).readPointer().equals(klass)) return;
            if (cstring(klass.add(16).readPointer()) !== pattern.type.name) return;
            if (cstring(klass.add(24).readPointer()) !== pattern.type.namespace) return;
            const key = pattern.type.namespace + "." + pattern.type.name;
            if (classes.has(key) && !classes.get(key).pointer.equals(klass)) throw new Error("Ambiguous runtime class " + key);
            classes.set(key, {pointer: klass, type: pattern.type});
        }, () => {
            try {
                for (const target of targets) {
                    const name = target.namespace + "." + target.name;
                    if (hud && ["BattleCanvasBase", "BattleInfomationManager", "BattleInfomationPoke",
                        "BattleInfomationType", "PokeTypeIcon"].includes(target.name) && !classes.has(name)) {
                        emit("optional_class_unavailable", {name}); continue;
                    }
                    if (!classes.has(name)) throw new Error("No validated runtime class for " + name);
                    emit("validated_class", {name, pointer: classes.get(name).pointer.toString()});
                }
                if (signals) { observeSignals(); return; }
                if (hud) {
                    let waiting = false;
                    function initializeHud() {
                        if (stopped) return;
                        try { observeHud(); }
                        catch (error) {
                            if (String(error).includes("Uninitialized fields")) {
                                if (!waiting) emit("hud_initialization_wait", {reason: String(error)});
                                waiting = true;
                                setTimeout(initializeHud, 1000);
                            } else fail(error);
                        }
                    }
                    initializeHud();
                    if (!battle) return;
                }
                const baseClass = classes.get("TMPro.TMP_Text");
                const derived = classes.get("TMPro.TextMeshProUGUI");
                if (!derived.pointer.add(88).readPointer().equals(baseClass.pointer)) throw new Error("Unexpected TMP inheritance");
                const fields = baseClass.pointer.add(128).readPointer();
                if (fields.isNull()) throw new Error("TMP fields are not initialized; no initialization calls allowed");
                let textOffset = null, dirtyOffset = null;
                for (const field of baseClass.type.fields) {
                    const entry = fields.add(field.index * 32);
                    if (cstring(entry.readPointer()) !== field.name || !entry.add(16).readPointer().equals(baseClass.pointer))
                        throw new Error("Runtime FieldInfo does not match metadata at " + field.name);
                    if (field.name === "m_text") textOffset = entry.add(24).readS32();
                    if (field.name === "m_IsTextBackingStringDirty") dirtyOffset = entry.add(24).readS32();
                }
                if (textOffset === null || textOffset < 24 || textOffset > 4096 || textOffset % 8 !== 0)
                    throw new Error("Invalid text field offset");
                if (dirtyOffset === null || dirtyOffset <= textOffset || dirtyOffset > 4096)
                    throw new Error("Missing or invalid backing-string dirty flag");
                emit("validated_field", {name: "TMPro.TMP_Text.m_text", offset: textOffset, dirtyOffset});
                const stringClass = classes.get("System.String").pointer;
                const objects = new Map();
                function readText(object) {
                    if (!object.readPointer().equals(derived.pointer)) throw new Error("Object class changed");
                    if (object.add(16).readPointer().isNull()) throw new Error("Destroyed Unity object");
                    if (object.add(dirtyOffset).readU8() !== 0) throw new Error("Backing string is dirty; value withheld");
                    const string = object.add(textOffset).readPointer();
                    if (string.isNull()) return "";
                    if (!string.readPointer().equals(stringClass)) throw new Error("Text field is not System.String");
                    const length = string.add(16).readS32();
                    if (length < 0 || length > 2048) throw new Error("Text length outside probe bound");
                    const text = string.add(20).readUtf16String(length);
                    if (!object.add(textOffset).readPointer().equals(string) || object.add(dirtyOffset).readU8() !== 0)
                        throw new Error("Text changed during read");
                    return text;
                }
                let initial = true;
                function foundObject(_, address) {
                    if (!address.and(7).isNull()) return;
                    try {
                        if (objects.has(address.toString())) return;
                        const text = readText(address);
                        objects.set(address.toString(), {address, text, cached: address.add(16).readPointer(), lastReadMs: Date.now()});
                        emit("ui_text_candidate", {object: address.toString(), text, phase: initial ? "initial" : "discovered",
                            visibility: "unverified", commandReady: null});
                    } catch (_) { /* Pointer references which are not text objects are rejected. */ }
                }
                scan([{bytes: pointerPattern(derived.pointer)}], foundObject, () => {
                    if (!objects.size) { fail("No validated TMP objects found"); return; }
                    initial = false;
                    emit("ready", {source: "ui_text", objects: objects.size, commandReadiness: "unverified",
                        elapsedMs: Date.now() - started, rediscoveryIntervalMs: 10000, pollIntervalMs: 100});
                    function rediscover() {
                        if (stopped) return;
                        scan([{bytes: pointerPattern(derived.pointer)}], foundObject, () => setTimeout(rediscover, 10000));
                    }
                    setTimeout(rediscover, 10000);
                    setInterval(() => {
                        if (stopped) return;
                        for (const [id, object] of objects) {
                            try {
                                if (!object.address.add(16).readPointer().equals(object.cached)) throw new Error("Unity object identity changed");
                                const text = readText(object.address);
                                object.lastReadMs = Date.now();
                                if (text !== object.text) {
                                    object.text = text;
                                    emit("ui_text_candidate", {object: id, text, phase: "changed",
                                        visibility: "unverified", commandReady: null});
                                }
                            } catch (error) {
                                objects.delete(id);
                                emit("object_invalidated", {object: id, message: String(error)});
                            }
                        }
                    }, 100);
                    if (battle) setInterval(() => {
                        if (stopped) return;
                        const now = Date.now();
                        const texts = [...objects.values()].filter(o => now - o.lastReadMs <= 250)
                            .map(o => ({object: o.address.toString(), text: o.text,
                                cached: o.cached.toString(), ageMs: now - o.lastReadMs}));
                        emit("ui_text_snapshot", {texts, trackedObjects: objects.size,
                            omittedStaleObjects: objects.size - texts.length, visibility: "unverified",
                            snapshotIntervalMs: 1000, atomic: false});
                    }, 1000);
                });
            } catch (error) { fail(error); }
        });

        function observeHud() {
            const prefix = "PKB.Battle.UserInterface.";
            const get = name => classes.get(name.includes(".") ? name : prefix + name);
            function verify(object, name) {
                if (object.isNull()) throw new Error("Missing " + name);
                if (!object.readPointer().equals(get(name).pointer)) {
                    const actual = object.readPointer();
                    if (!actual.add(120).readPointer().equals(actual)) throw new Error("Invalid class for " + name);
                    throw new Error("Expected " + name + "; found " + cstring(actual.add(24).readPointer()) + "." + cstring(actual.add(16).readPointer()));
                }
            }
            function fieldMap(target) {
                const table = target.pointer.add(128).readPointer(), result = {};
                if (table.isNull()) throw new Error("Uninitialized fields for " + target.type.name);
                for (const field of target.type.fields) {
                    const entry = table.add(field.index * 32);
                    if (cstring(entry.readPointer()) !== field.name || !entry.add(16).readPointer().equals(target.pointer))
                        throw new Error("Field mismatch: " + target.type.name + "." + field.name);
                    const offset = entry.add(24).readS32();
                    if (offset < -1 || offset > 16384) throw new Error("Invalid field offset");
                    result[field.name] = offset;
                }
                return result;
            }
            const hubFields = fieldMap(get("BattleUIHub"));
            const managerFields = fieldMap(get("HeadUpDisplayManager"));
            const itemFields = fieldMap(get("HeadUpDisplayItem"));
            const baseFields = fieldMap(get("HeadUpItemBase"));
            const textFields = fieldMap(get("TMPro.TMP_Text"));
            const msFields = fieldMap(get("PKB.MessageStudio.MSText"));
            const inspectorFields = fieldMap(get("PKB.MessageStudio.MSTextInspector"));
            const inspectorBaseFields = fieldMap(get("PKB.MessageStudio.MSTextInspectorBase"));
            if (!get("PKB.MessageStudio.MSTextInspector").pointer.add(88).readPointer().equals(get("PKB.MessageStudio.MSTextInspectorBase").pointer))
                throw new Error("Unexpected text inspector inheritance");
            const listType = READER_CONFIG.metadata.types.find(t => t.namespace === "System.Collections.Generic" && t.name === "List`1");
            function address(object, fields, name, staticField = false) {
                const offset = fields[name];
                if (!Number.isInteger(offset) || offset < (staticField ? 0 : 16)) throw new Error("Missing field " + name);
                return object.add(offset);
            }
            function boolean(object, fields, name) {
                const value = address(object, fields, name).readU8();
                if (value > 1) throw new Error("Invalid Boolean " + name);
                return value === 1;
            }
            if (!get("HeadUpDisplayItem").pointer.add(88).readPointer().equals(get("HeadUpItemBase").pointer))
                throw new Error("Unexpected HUD inheritance");
            if (!get("TMPro.TextMeshProUGUI").pointer.add(88).readPointer().equals(get("TMPro.TMP_Text").pointer))
                throw new Error("Unexpected TMP inheritance");
            function readLabel(item, field, sourceFields = baseFields) {
                const owner = sourceFields === null ? item : address(item, sourceFields, field).readPointer();
                let label = owner;
                if (label.isNull()) return null;
                if (label.readPointer().equals(get("PKB.MessageStudio.MSText").pointer)) {
                    const candidates = new Map();
                    for (const reference of ["_textInspector", "_msTextInspector"]) {
                        const inspector = address(label, msFields, reference).readPointer();
                        if (inspector.isNull()) continue;
                        verify(inspector, "PKB.MessageStudio.MSTextInspector");
                        for (const [fields, member] of [[inspectorFields, "_tmproUgui"], [inspectorBaseFields, "_tmpro"]]) {
                            const text = address(inspector, fields, member).readPointer();
                            if (!text.isNull()) candidates.set(text.toString(), text);
                        }
                    }
                    if (!candidates.size) return null;
                    if (candidates.size !== 1) throw new Error("Ambiguous inspector label for " + field);
                    label = [...candidates.values()][0];
                }
                if (!label.readPointer().equals(get("TMPro.TextMeshProUGUI").pointer)) {
                    const type = label.readPointer();
                    if (!type.add(120).readPointer().equals(type)) throw new Error("Invalid label class");
                    throw new Error("HUD " + field + " label type " + cstring(type.add(24).readPointer()) + "." + cstring(type.add(16).readPointer()));
                }
                verify(label, "TMPro.TextMeshProUGUI");
                const cached = label.add(16).readPointer();
                if (cached.isNull()) throw new Error("Destroyed label");
                if (boolean(label, textFields, "m_IsTextBackingStringDirty")) throw new Error("Dirty label");
                const value = address(label, textFields, "m_text").readPointer();
                let text = "";
                if (!value.isNull()) {
                    verify(value, "System.String");
                    const length = value.add(16).readS32();
                    if (length < 0 || length > 256) throw new Error("HUD label exceeds length bound");
                    text = value.add(20).readUtf16String(length);
                }
                if (!address(label, textFields, "m_text").readPointer().equals(value) ||
                    !label.add(16).readPointer().equals(cached) || boolean(label, textFields, "m_IsTextBackingStringDirty"))
                    throw new Error("Label changed during read");
                return {object: label.toString(), owner: owner.toString(), text};
            }
            function arrayItems(collection, itemType = "HeadUpDisplayItem") {
                if (collection.isNull()) throw new Error("Missing HUD collection");
                let array = collection, count;
                const klass = collection.readPointer();
                if (!klass.add(120).readPointer().equals(klass)) throw new Error("Invalid collection class");
                const name = cstring(klass.add(16).readPointer());
                if (name === "List`1" && cstring(klass.add(24).readPointer()) === "System.Collections.Generic") {
                    if (!listType) throw new Error("List metadata missing");
                    const fields = fieldMap({pointer: klass, type: listType});
                    count = address(collection, fields, "_size").readS32();
                    array = address(collection, fields, "_items").readPointer();
                } else if (name !== itemType + "[]") throw new Error("Unsupported collection " + name);
                if (array.isNull()) throw new Error("Missing HUD array");
                const arrayClass = array.readPointer();
                if (!arrayClass.add(120).readPointer().equals(arrayClass) ||
                    cstring(arrayClass.add(16).readPointer()) !== itemType + "[]") throw new Error("Unexpected array class");
                const capacity = array.add(24).readU64().toNumber();
                if (!array.add(16).readPointer().isNull() || capacity > 16) throw new Error("Invalid HUD array bounds");
                if (count === undefined) count = capacity;
                if (count < 0 || count > capacity) throw new Error("Invalid HUD collection length");
                return Array.from({length: count}, (_, i) => array.add(32 + i * 8).readPointer());
            }
            const staticFields = get("BattleUIHub").pointer.add(184).readPointer();
            if (staticFields.isNull()) throw new Error("Missing HUD singleton storage");
            const singleton = address(staticFields, hubFields, "_instance", true);
            function snapshot() {
                const hub = singleton.readPointer(); verify(hub, "BattleUIHub");
                const manager = address(hub, hubFields, "<HeadUpDisplayManager>k__BackingField").readPointer();
                verify(manager, "HeadUpDisplayManager");
                const items = [];
                for (const [side, field] of [["player", "_playerheadUpDisplayItems"], ["enemy", "_enemyheadUpDisplayItems"]]) {
                    const collection = address(manager, managerFields, field).readPointer();
                    const entries = arrayItems(collection);
                    for (let index = 0; index < entries.length; index++) {
                        const item = entries[index]; verify(item, "HeadUpDisplayItem");
                        const cached = item.add(16).readPointer();
                        if (cached.isNull()) throw new Error("Destroyed HUD item");
                        if (!address(item, itemFields, "<Manager>k__BackingField").readPointer().equals(manager))
                            throw new Error("HUD owner mismatch");
                        const displayFlag = boolean(item, itemFields, "<IsDisplay>k__BackingField");
                        const hpAnimating = boolean(item, baseFields, "_isPlaying");
                        const labels = {};
                        if (displayFlag && !hpAnimating) {
                            for (const field of (side === "player" ? ["Name", "CurrentHitPoint", "MaxHitPoint"] : ["Name", "CurrentHitRate"]))
                                labels[field] = readLabel(item, field);
                        }
                        items.push({side, collectionIndex: index, object: item.toString(), cached: cached.toString(),
                            displayFlag, hpAnimating, labels});
                    }
                }
                return {hub: hub.toString(), manager: manager.toString(), items, commandReady: null,
                    visibility: "display_flag_only", slotMapping: "collection_index_unverified"};
            }
            emit("hud_fields", {hub: hubFields, manager: managerFields, item: itemFields, base: baseFields});
            // Bounded UI graph for offline attribution. Runtime FieldInfo supplies
            // primitive encodings; value types stay opaque. Never call Unity APIs.
            // Nodes outside the metadata allowlist remain references, not expanded.
            function captureUiGraph() {
                const nodes = [], queue = [], seen = new Set();
                const selectedFields = READER_CONFIG.uiFields;
                const trustedPlayerPokemon = new Set();
                let truncated = false;
                const hub = singleton.readPointer(); verify(hub, "BattleUIHub");
                function reference(object, depth, playerOwnedPokemon) {
                    if (object.isNull()) return null;
                    const id = object.toString();
                    // Do not spend the node budget on engine objects or delegates.
                    // Only explicitly selected gameplay objects reached from the
                    // BattleUIHub graph may be expanded.
                    try {
                        const k = object.readPointer();
                        if (!k.add(120).readPointer().equals(k)) throw new Error("Invalid reference class");
                        const name = cstring(k.add(16).readPointer()), ns = cstring(k.add(24).readPointer());
                        if (name === "PokemonData" && ns === "") {
                            if (playerOwnedPokemon) trustedPlayerPokemon.add(id);
                            if (!trustedPlayerPokemon.has(id))
                                return {object: id, type: ".PokemonData", opaque: true,
                                    withheld: "not_proven_player_owned"};
                        }
                        const element = name.endsWith("[]") ? name.slice(0, -2) : name;
                        if (!READER_CONFIG.metadata.types.some(t => t.name === element && t.namespace === ns))
                            return {object: id, type: ns + "." + name, opaque: true};
                    } catch (error) { return {object: id, unavailable: String(error)}; }
                    if (!seen.has(id)) {
                        if (depth > 14 || seen.size >= 1536) truncated = true;
                        else { seen.add(id); queue.push({object, depth}); }
                    }
                    return {object: id};
                }
                const root = reference(hub, 0);
                while (queue.length) {
                    const {object, depth} = queue.shift();
                    const node = {object: object.toString(), fields: {}};
                    nodes.push(node);
                    try {
                        const klass = object.readPointer();
                        if (!klass.add(120).readPointer().equals(klass)) throw new Error("Invalid class identity");
                        const name = cstring(klass.add(16).readPointer());
                        const namespace = cstring(klass.add(24).readPointer());
                        node.type = namespace + "." + name;
                        if (node.type === "System.String") {
                            const count = object.add(16).readS32();
                            if (count < 0 || count > 2048) throw new Error("String bound exceeded");
                            node.text = object.add(20).readUtf16String(count);
                            continue;
                        }
                        // Only arrays of explicitly selected classes are walked.
                        if (name.endsWith("[]")) {
                            const elementName = name.slice(0, -2);
                            const element = READER_CONFIG.metadata.types.find(t => t.name === elementName &&
                                t.namespace === namespace && (selectedFields[namespace + "." + elementName] ||
                                    (namespace === "PKB.MessageStudio" && elementName === "MSText")));
                            if (!element) { node.opaque = true; continue; }
                            const count = object.add(24).readU64().toNumber();
                            if (!object.add(16).readPointer().isNull() || count > 256) throw new Error("Array bound exceeded");
                            // These battle value types are inline, not managed
                            // references. Live native-v3 evidence established a
                            // four-byte SelectPosition and a one-byte
                            // SelectErrorCode. Keep their meanings unpromoted.
                            if (namespace === "PKB.Battle" &&
                                    ["SelectPosition", "SelectErrorCode"].includes(elementName)) {
                                const elementSize = elementName === "SelectPosition" ? 4 : 1;
                                node.valueElements = Array.from({length: count}, (_, i) => ({
                                    opaque: true,
                                    prefixHex: Array.from(new Uint8Array(object.add(32 + i * elementSize).readByteArray(elementSize)),
                                        b => b.toString(16).padStart(2, "0")).join(""),
                                    prefixBytes: elementSize,
                                }));
                                continue;
                            }
                            node.elements = Array.from({length: count}, (_, i) => reference(object.add(32 + i * 8).readPointer(), depth + 1));
                            continue;
                        }
                        const matches = READER_CONFIG.metadata.types.filter(t => t.name === name && t.namespace === namespace);
                        if (matches.length !== 1) { node.opaque = true; continue; }
                        if (["TMPro.TextMeshProUGUI", "PKB.MessageStudio.MSText"].includes(node.type)) {
                            node.cached = object.add(16).readPointer().toString();
                            node.text = readLabel(object, "graph_text", null);
                            continue;
                        }
                        let current = klass, inherited = 0;
                        while (!current.isNull() && inherited++ < 5) {
                            if (!current.add(120).readPointer().equals(current)) throw new Error("Invalid parent class");
                            const cn = cstring(current.add(16).readPointer()), ns = cstring(current.add(24).readPointer());
                            const definitions = READER_CONFIG.metadata.types.filter(t => t.name === cn && t.namespace === ns);
                            if (definitions.length !== 1) break;
                            const wanted = selectedFields[ns + "." + cn];
                            if (!wanted) { current = current.add(88).readPointer(); continue; }
                            const target = {pointer: current, type: definitions[0]};
                            let offsets;
                            try { offsets = fieldMap(target); }
                            catch (error) {
                                if (!String(error).includes("Uninitialized fields")) throw error;
                                (node.partialErrors ||= []).push(String(error));
                                current = current.add(88).readPointer(); continue;
                            }
                            const table = current.add(128).readPointer();
                            for (const f of target.type.fields) {
                                if (!wanted.includes(f.name)) continue;
                                const key = ns + "." + cn + "." + f.name;
                                try {
                                    const type = table.add(f.index * 32 + 8).readPointer();
                                    const bits = type.add(8).readU32(), code = (bits >>> 16) & 255;
                                    if ((bits & 0x10) !== 0 || offsets[f.name] < 16) continue; // static/literal
                                    const value = object.add(offsets[f.name]);
                                    const field = {offset: offsets[f.name], typeCode: code};
                                    if (code === 2) { const b = value.readU8(); if (b > 1) throw new Error("Invalid bool"); field.value = !!b; }
                                    else if (code === 4) field.value = value.readS8();
                                    else if (code === 5) field.value = value.readU8();
                                    else if (code === 6) field.value = value.readS16();
                                    else if (code === 7 || code === 3) field.value = value.readU16();
                                    else if (code === 8) field.value = value.readS32();
                                    else if (code === 9) field.value = value.readU32();
                                    else if (code === 10) field.valueDecimal = value.readS64().toString();
                                    else if (code === 11) field.valueDecimal = value.readU64().toString();
                                    else if (code === 12 || code === 13) {
                                        const number = code === 12 ? value.readFloat() : value.readDouble();
                                        if (!Number.isFinite(number)) throw new Error("Non-finite float");
                                        field.value = number;
                                    }
                                    else if (code === 17) {
                                        // Value type size/enum semantics are not resolved. Preserve
                                        // only a bounded prefix; never expose this as a decoded value.
                                        field.opaque = true;
                                        field.prefixHex = Array.from(new Uint8Array(value.readByteArray(4)), b => b.toString(16).padStart(2, "0")).join("");
                                        field.prefixBytes = 4;
                                    }
                                    else if ([14, 18, 20, 21, 28, 29].includes(code)) {
                                        // Player-owned only. Do not trust EffectList._poke,
                                        // BattleInfomationItem._pokemonData, enemy HUD, or
                                        // target-button BattlePokemon: those can be opponents.
                                        const playerPokemonReference =
                                            (node.type === "PKB.Battle.UserInterface.BattleTopManager" &&
                                                f.name === "<PlayerPoke>k__BackingField") ||
                                            (node.type === "PKB.Battle.UserInterface.BattleMoveBtnManager" &&
                                                f.name === "_playerPoke") ||
                                            (node.type === "PKB.Battle.UserInterface.BattleTargetUiCanvas" &&
                                                f.name === "_pokemonData") ||
                                            (node.type === "PKB.Battle.UserInterface.PlayerPokePlate" &&
                                                f.name === "<BattlePokemon>k__BackingField") ||
                                            (node.type === "PKB.Battle.UserInterface.ChangeOverView" &&
                                                f.name === "_pokemon") ||
                                            (node.type === ".PokePlateSelectProcessor" && f.name === "_pokemon") ||
                                            (node.type === ".MegaSelectProcessor" && f.name === "_pokemon");
                                        field.reference = reference(value.readPointer(), depth + 1, playerPokemonReference);
                                    }
                                    else field.opaque = true;
                                    node.fields[key] = field;
                                } catch (error) { node.fields[key] = {unavailable: String(error)}; }
                            }
                            current = current.add(88).readPointer();
                        }
                        if (!object.readPointer().equals(klass)) throw new Error("Object class changed during read");
                    } catch (error) { node.unavailable = String(error); }
                }
                if (!singleton.readPointer().equals(hub)) throw new Error("UI singleton changed during graph read");
                return {root, nodes, truncated, maxNodes: 1536, maxDepth: 14, capturePolicy: "focused_ui_native_v4",
                    visibility: "unverified", atomic: false, stateAuthority: false};
            }
            if (battle) {
                // Popup lifecycle evidence is small enough to poll at text cadence.
                // Repeated identical text can still produce animation/time changes.
                function popupFields(object, name) {
                    if (object.isNull()) throw new Error("Missing " + name);
                    const klass = object.readPointer();
                    if (!klass.add(120).readPointer().equals(klass) ||
                        cstring(klass.add(16).readPointer()) !== name ||
                        cstring(klass.add(24).readPointer()) !== "PKB.Battle.UserInterface")
                        throw new Error("Unexpected popup class " + name);
                    const type = READER_CONFIG.metadata.types.find(t => t.name === name && t.namespace === "PKB.Battle.UserInterface");
                    if (!type) throw new Error("Missing popup metadata " + name);
                    return fieldMap({pointer: klass, type});
                }
                let previousPopup = "", popupError = "", lastPopupTime = 0;
                setInterval(() => {
                    if (stopped) return;
                    try {
                        const hub = singleton.readPointer(); verify(hub, "BattleUIHub");
                        const manager = address(hub, hubFields, "<SubAnnounceManager>k__BackingField").readPointer();
                        const fields = popupFields(manager, "SubAnnounceManager");
                        const collection = address(manager, fields, "_subAnnounceItems").readPointer();
                        const items = arrayItems(collection, "SubAnnounceItem").map((item, index) => {
                            const itemFields = popupFields(item, "SubAnnounceItem");
                            const controller = address(item, itemFields, "_controller").readPointer();
                            const animation = popupFields(controller, "BattleUITweenController");
                            const time = address(controller, animation, "_currentTime").readFloat();
                            if (!Number.isFinite(time) || time < 0) throw new Error("Invalid popup animation time");
                            return {object: item.toString(), collectionIndex: index,
                                description: readLabel(item, "Description", itemFields),
                                afterDescription: readLabel(item, "AfterDescription", itemFields),
                                animationPlaying: boolean(controller, animation, "<IsPlayAnimation>k__BackingField"),
                                animationTime: time,
                                animationState: address(controller, animation, "_currentState").readS32(),
                                controller: controller.toString(),
                                visibility: "unverified", side: null, activationVerified: false};
                        });
                        if (!singleton.readPointer().equals(hub)) throw new Error("Popup hub changed");
                        const value = {manager: manager.toString(), items, pollIntervalMs: 100,
                            heartbeatIntervalMs: 1000, stateAuthority: false};
                        const serialized = JSON.stringify(value), now = Date.now();
                        if (serialized !== previousPopup || now-lastPopupTime >= 1000) {
                            emit("popup_snapshot_candidate", value);
                            previousPopup = serialized; lastPopupTime = now;
                        }
                        popupError = "";
                    } catch (error) {
                        if (String(error) !== popupError) emit("popup_unavailable", {reason: String(error)});
                        popupError = String(error); previousPopup = "";
                    }
                }, 100);
                let graphError = "", graphReady = false;
                setInterval(() => {
                    if (stopped) return;
                    try {
                        const graph = captureUiGraph();
                        emit("battle_ui_graph_candidate", graph); graphError = "";
                        if (!graphReady && graph.nodes[0] && !graph.nodes[0].unavailable) {
                            graphReady = true;
                            emit("ready", {source: "bounded battle UI graph", pollIntervalMs: 1000,
                                commandReadiness: "unverified", fieldsValidatedAgainstScreen: false});
                        }
                    }
                    catch (error) {
                        if (String(error) !== graphError) emit("battle_ui_graph_unavailable", {reason: String(error)});
                        graphError = String(error);
                    }
                }, 1000);
            }
            let initialized = false, lastError = "", lastDetailError = "";
            function details() {
                const hub = singleton.readPointer(); verify(hub, "BattleUIHub");
                const manager = address(hub, hubFields, "<BattleInfomationManager>k__BackingField").readPointer();
                verify(manager, "BattleInfomationManager");
                const fields = fieldMap(get("BattleInfomationManager"));
                if (!get("BattleInfomationManager").pointer.add(88).readPointer().equals(get("BattleCanvasBase").pointer))
                    throw new Error("Unexpected information manager inheritance");
                const canvas = fieldMap(get("BattleCanvasBase"));
                const active = boolean(manager, canvas, "<IsActiveController>k__BackingField");
                if (!active) return {controllerActive: false, labels: {}, visibility: "unverified", stateAuthority: false};
                const collection = address(manager, fields, "_battleInfomationPoke").readPointer();
                const items = arrayItems(collection, "BattleInfomationPoke");
                const itemMap = fieldMap(get("BattleInfomationPoke"));
                const panels = items.map((item, index) => {
                    verify(item, "BattleInfomationPoke");
                    const labels = {};
                    for (const field of ["Name", "_conditionText", "_abilityText", "_itemText"])
                        labels[field] = readLabel(item, field, itemMap);
                    return {panelIndex: index, object: item.toString(), labels, visibility: "unverified"};
                });
                return {manager: manager.toString(), controllerActive: active,
                    panels, visibility: "unverified", stateAuthority: false};
            }
            function poll() {
                if (stopped) return;
                try {
                    const value = snapshot();
                    if (JSON.stringify(value) !== JSON.stringify(snapshot())) throw new Error("HUD changed during snapshot");
                    emit("hud_snapshot_candidate", value);
                    lastError = "";
                    if (!initialized) {
                        initialized = true;
                        emit("ready", {source: "HUD-owned labels", pollIntervalMs: 500, commandReadiness: "unverified"});
                    }
                } catch (error) {
                    if (String(error) !== lastError) emit("hud_unavailable", {reason: String(error)});
                    lastError = String(error);
                }
                try {
                    const value = details();
                    if (JSON.stringify(value) !== JSON.stringify(details())) throw new Error("Information changed during read");
                    emit("battle_info_candidate", value);
                    lastDetailError = "";
                } catch (error) {
                    if (String(error) !== lastDetailError) emit("battle_info_unavailable", {reason: String(error)});
                    lastDetailError = String(error);
                }
            }
            poll(); setInterval(poll, 500);
        }

        function observeSignals() {
            const prefix = "PKB.Battle.UserInterface.";
            function klass(name) { return classes.get(prefix + name); }
            function fieldMap(name) {
                const target = klass(name);
                const table = target.pointer.add(128).readPointer();
                const result = {};
                if (table.isNull()) throw new Error("Fields not initialized for " + name);
                for (const field of target.type.fields) {
                    const entry = table.add(field.index * 32);
                    if (cstring(entry.readPointer()) !== field.name || !entry.add(16).readPointer().equals(target.pointer))
                        throw new Error("FieldInfo mismatch for " + name + "." + field.name);
                    const offset = entry.add(24).readS32();
                    if (offset < -1 || offset > 16384) throw new Error("Field offset outside probe bounds");
                    result[field.name] = offset;
                }
                return result;
            }
            const hubFields = fieldMap("BattleUIHub");
            const baseFields = fieldMap("BattleCanvasBase");
            const animFields = fieldMap("BattleUIAnimSequencerModule");
            const hubClass = klass("BattleUIHub").pointer;
            const staticFields = hubClass.add(184).readPointer();
            if (staticFields.isNull() || hubFields._instance < 0) throw new Error("Battle UI singleton not initialized");
            const instanceAddress = staticFields.add(hubFields._instance);
            function boolean(address) {
                const value = address.readU8();
                if (value > 1) throw new Error("Invalid Boolean field");
                return value === 1;
            }
            function verifyObject(object, name) {
                if (object.isNull() || !object.readPointer().equals(klass(name).pointer))
                    throw new Error("Missing or changed " + name + " object");
            }
            function manager(hub, name) {
                const offset = hubFields["<" + name + ">k__BackingField"];
                if (offset === undefined || offset < 16) throw new Error("Manager field missing");
                const object = hub.add(offset).readPointer();
                verifyObject(object, name);
                if (!klass(name).pointer.add(88).readPointer().equals(klass("BattleCanvasBase").pointer))
                    throw new Error("Unexpected manager inheritance");
                const animation = object.add(baseFields._animModule).readPointer();
                verifyObject(animation, "BattleUIAnimSequencerModule");
                return {object: object.toString(),
                    controllerActive: boolean(object.add(baseFields["<IsActiveController>k__BackingField"])),
                    animationPlaying: boolean(animation.add(animFields["<IsPlayAnimation>k__BackingField"])),
                    animationState: animation.add(animFields._currentState).readS32()};
            }
            let previous = "", initialized = false;
            emit("signal_fields", {hub: hubFields, canvas: baseFields, animation: animFields});
            function readSnapshot() {
                const hub = instanceAddress.readPointer();
                verifyObject(hub, "BattleUIHub");
                const snapshot = {hub: hub.toString(), top: manager(hub, "BattleTopManager"),
                    moves: manager(hub, "BattleMoveBtnManager"), commandReady: null};
                if (!instanceAddress.readPointer().equals(hub)) throw new Error("UI singleton changed during read");
                return snapshot;
            }
            function poll() {
                if (stopped) return;
                try {
                    const snapshot = readSnapshot();
                    const serialized = JSON.stringify(snapshot);
                    if (serialized !== JSON.stringify(readSnapshot())) return;
                    if (serialized !== previous) {
                        emit("command_signal_candidate", snapshot);
                        previous = serialized;
                    }
                    if (!initialized) {
                        initialized = true;
                        emit("ready", {commandReadiness: "unverified", pollIntervalMs: 100,
                            source: "BattleCanvasBase controller and animation fields"});
                    }
                } catch (error) {
                    const unavailable = String(error);
                    if (previous !== unavailable) emit("command_signal_unavailable", {reason: unavailable, commandReady: null});
                    previous = unavailable;
                }
            }
            poll();
            setInterval(poll, 100);
        }
    } catch (error) { fail(error); }
})();
