/* Observation-only experimental agent. No replacements, writes, or game input.
 * Text setters are candidate evidence, NOT proof of screen visibility/readiness.
 */
"use strict";
(() => {
    let sequence = 0;
    let overflow = false;
    function emit(kind, fields = {}) {
        if (overflow) return;
        if (sequence >= READER_CONFIG.maxEvents) {
            overflow = true;
            send({sequence: ++sequence, kind: "overflow", deviceWallMs: Date.now()});
            return;
        }
        send({sequence: ++sequence, kind, deviceWallMs: Date.now(), ...fields});
    }
    function fail(error) { emit("error", {message: String(error), stack: error.stack}); }
    const modules = Process.enumerateModules();
    emit("runtime", {arch: Process.arch, pointerSize: Process.pointerSize, platform: Process.platform});
    for (const module of modules.filter(m => /il2cpp|unity|houdini|nativebridge/i.test(m.name))) {
        emit("module", {name: module.name, base: module.base.toString(), size: module.size});
    }
    if (READER_CONFIG.mode === "modules") {
        emit("ready", {il2cppVisible: modules.some(m => m.name === "libil2cpp.so")});
        return;
    }
    if (READER_CONFIG.mode === "memory-text") {
        // A bounded exact-match experiment, not a general string/heap dump.
        // These labels were manually verified on the current idle-menu image.
        const labels = ["Missions", "Mailbox", "Submenu"];
        const ranges = Process.enumerateRanges({protection: "rw-", coalesce: false})
            .filter(r => !r.file);
        const byteLimit = 2 * 1024 * 1024 * 1024;
        let scanned = 0, matches = 0, failures = 0;
        const started = Date.now();
        emit("scan_started", {labels, byteLimit, eligibleRanges: ranges.length,
            eligibleBytes: ranges.reduce((n, r) => n + r.size, 0)});
        const patterns = labels.map(text => ({text, pattern: Array.from(text)
            .map(c => c.charCodeAt(0).toString(16).padStart(2, "0") + " 00").join(" ")}));
        const queue = [];
        for (const r of ranges) {
            for (let offset = 0; offset < r.size && scanned < byteLimit; offset += 1024 * 1024) {
                const size = Math.min(1024 * 1024, r.size - offset, byteLimit - scanned);
                queue.push({base: r.base.add(offset), size});
                scanned += size;
            }
        }
        scanned = 0;
        function next() {
            if (overflow) return;
            if (queue.length === 0 || Date.now() - started > 20000) {
                emit("scan_finished", {scannedBytes: scanned, matches, failures,
                    remainingChunks: queue.length, elapsedMs: Date.now() - started});
                emit("ready", {exactMemoryMatches: matches, commandReadiness: "unverified"});
                return;
            }
            const chunk = queue.shift();
            for (const item of patterns) {
                try {
                    for (const match of Memory.scanSync(chunk.base, chunk.size, item.pattern)) {
                        // IL2CPP 64-bit string candidate: two pointers then length,
                        // then UTF-16. Validate length; never follow arbitrary objects.
                        const length = match.address.sub(4).readS32();
                        const text = match.address.readUtf16String(item.text.length);
                        if (text !== item.text) continue;
                        matches++;
                        emit("memory_text_match", {text, address: match.address.toString(),
                            classPointer: length === item.text.length ? match.address.sub(20).readPointer().toString() : null,
                            layout: length === item.text.length ? "candidate_64bit_il2cpp_string" : "raw_utf16_match",
                            visibility: "unverified"});
                        if (matches >= 100) { queue.length = 0; break; }
                    }
                } catch (error) { failures++; }
            }
            scanned += chunk.size;
            setImmediate(next);
        }
        setImmediate(next);
        return;
    }
    if (!modules.some(m => m.name === "libil2cpp.so")) {
        fail(new Error("libil2cpp.so is not visible in this execution realm; no further calls attempted"));
        return;
    }
    Il2Cpp.perform(() => {
        emit("il2cpp", {unityVersion: Il2Cpp.unityVersion});
        const assemblies = Il2Cpp.domain.assemblies;
        for (const assembly of assemblies) {
            emit("assembly", {name: assembly.name, classCount: assembly.image.classCount});
        }
        if (READER_CONFIG.mode === "discover") {
            // Metadata only: do not dump object values or call game methods.
            for (const assembly of assemblies) {
                if (/^(mscorlib|System|Mono|netstandard|Firebase|Google|Unity\.)/.test(assembly.name)) continue;
                for (const klass of assembly.image.classes) {
                    const name = `${klass.namespace}.${klass.name}`;
                    if (!/battle.*(log|message|command|phase|ui)|(?:log|message|command).*battle|TMP_Text|TextMeshPro|UnityEngine.UI.Text/i.test(name)) continue;
                    emit("class", {assembly: assembly.name, name,
                        methods: klass.methods.map(m => ({name: m.name, static: m.isStatic,
                            returns: m.returnType.name,
                            parameters: m.parameters.map(p => ({name: p.name, type: p.type.name}))})),
                        fields: klass.fields.map(f => ({name: f.name, type: f.type.name, static: f.isStatic}))});
                }
            }
            emit("ready", {metadataOnly: true});
            return;
        }
        let hooks = 0;
        const hooked = new Set();
        for (const [assemblyName, className] of [
            ["Unity.TextMeshPro", "TMPro.TMP_Text"],
            ["UnityEngine.UI", "UnityEngine.UI.Text"],
        ]) {
            const assembly = assemblies.find(a => a.name === assemblyName);
            const klass = assembly?.image.tryClass(className);
            if (!klass) continue;
            for (const method of klass.methods) {
                if (method.isStatic || !["set_text", "SetText"].includes(method.name)) continue;
                if (!method.parameters.length || method.parameters[0].type.name !== "System.String") continue;
                if (method.virtualAddress.isNull() || hooked.has(method.virtualAddress.toString())) continue;
                hooked.add(method.virtualAddress.toString());
                const origin = `${className}.${method.name}/${method.parameterCount}`;
                Interceptor.attach(method.virtualAddress, {
                    onEnter(args) {
                        try {
                            const text = args[1].isNull() ? "" : new Il2Cpp.String(args[1]).content;
                            if (text === null || text.length > 2048) return;
                            emit("text_candidate", {origin, object: args[0].toString(), text,
                                visibility: "unverified", commandReady: null});
                        } catch (error) { fail(error); }
                    }
                });
                hooks++;
                emit("hook", {origin});
            }
        }
        if (hooks === 0) throw new Error("No supported text setter found; inspect metadata before broadening hooks");
        emit("ready", {hooks, commandReadiness: "unverified"});
    }).catch(fail);
})();
