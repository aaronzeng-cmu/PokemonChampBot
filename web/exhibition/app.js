(() => {
  "use strict";

  // Supports:
  //  1) Same-origin local server (http://127.0.0.1:8787)
  //  2) Direct file:// double-click (automatically targets local server at http://127.0.0.1:8787)
  //  3) Static GitHub Pages hosting (?api=https://your-backend.example.com or window.EXHIBITION_API_BASE)
  const urlParams = new URLSearchParams(window.location.search);
  const DEFAULT_LOCAL_API = "http://127.0.0.1:8787";
  const RAW_API =
    urlParams.get("api") ||
    window.EXHIBITION_API_BASE ||
    (window.location.protocol === "file:" ? DEFAULT_LOCAL_API : "");
  const API_BASE = RAW_API.replace(/\/$/, "");
  const STORAGE_KEY = "vgc_exhibition_active_battle_v1";

  const state = {
    config: null,
    scoreboard: null,
    selectedTeamId: null,
    previewOrder: [], // 1-based indices e.g. [1, 2, 3, 4]
    battleId: null,
    playerToken: null,
    battle: null,
    selectedSlot0: null,
    selectedSlot1: null,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);

  async function api(path, opts = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    if (state.playerToken) headers["X-Player-Token"] = state.playerToken;
    const res = await fetch(`${API_BASE}${path}`, {
      method: opts.method || "GET",
      headers,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  function showError(msg) {
    const el = $("error-box");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function saveActiveSession(battleId, playerToken) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ battleId, playerToken, savedAt: Date.now() }));
  }

  function clearActiveSession() {
    localStorage.removeItem(STORAGE_KEY);
  }

  function loadActiveSession() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  function setScreen(name) {
    $("screen-picker").classList.toggle("hidden", name !== "picker");
    $("screen-preview").classList.toggle("hidden", name !== "preview");
    $("screen-arena").classList.toggle("hidden", name !== "arena");
    $("btn-home").classList.toggle("hidden", name === "picker");
  }

  function pct(x) {
    return x == null ? "—" : `${(100 * x).toFixed(1)}%`;
  }

  function renderScoreboard() {
    const sb = state.scoreboard;
    if (!sb) return;
    $("sb-reg").textContent = `Reg ${sb.regulation}`;
    const lt = sb.lifetime;
    const cards = [
      { k: "Bot W–L–D", v: `${lt.bot_wins}–${lt.bot_losses}–${lt.draws}` },
      { k: "Bot Win Rate", v: pct(lt.bot_win_rate) },
      { k: "Adjudicated Games", v: `${lt.adjudicated_human_games}` },
      { k: "Valid Forfeits", v: `${lt.valid_forfeits_human} human / ${lt.valid_forfeits_bot} bot` },
      { k: "Abandoned (Excl.)", v: `${lt.abandoned_disconnects}` },
    ];
    $("sb-cards").innerHTML = cards
      .map((c) => `<div class="stat-card"><div class="k">${c.k}</div><div class="v">${c.v}</div></div>`)
      .join("");

    if (!sb.by_version_and_sheet.length) {
      $("sb-breakdown-wrap").innerHTML = `<p class="sub">No adjudicated human exhibition matches recorded yet for Reg ${sb.regulation}.</p>`;
      return;
    }
    const rows = sb.by_version_and_sheet
      .map(
        (r) =>
          `<tr>
            <td><code>${r.model_version}</code></td>
            <td>${r.sheet_mode.toUpperCase()}</td>
            <td><strong>${r.bot_wins}–${r.bot_losses}–${r.draws}</strong></td>
            <td>${r.adjudicated_human_games}</td>
            <td>${pct(r.bot_win_rate)}</td>
            <td>${r.valid_forfeits_human}</td>
            <td>${r.abandoned_disconnects}</td>
          </tr>`
      )
      .join("");
    $("sb-breakdown-wrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Model Version</th><th>Sheet</th><th>Bot W–L–D</th>
            <th>Adjudicated</th><th>Bot Win %</th><th>Forfeits</th><th>Abandoned</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  function renderTeamPicker() {
    const cfg = state.config;
    const grid = $("team-grid");
    grid.innerHTML = "";
    cfg.pool_teams.forEach((team) => {
      const card = document.createElement("div");
      card.className = "team-card" + (state.selectedTeamId === team.team_id ? " selected" : "");
      card.innerHTML = `
        <div class="tc-head"><span>${team.name}</span><span class="mono sub">${team.team_id}</span></div>
        <div class="mon-chips">${team.mons.map((m) => `<span class="mon-chip">${m.species}</span>`).join("")}</div>
      `;
      card.addEventListener("click", () => {
        state.selectedTeamId = team.team_id;
        $("selected-team-label").textContent = `Selected: ${team.name} — ${team.summary}`;
        $("btn-start-battle").disabled = false;
        renderTeamPicker();
      });
      grid.appendChild(card);
    });
  }

  function renderPreview() {
    const b = state.battle;
    $("preview-sheet-badge").textContent = b.sheet_mode.toUpperCase();
    $("preview-opp-mode").textContent = b.sheet_mode === "ots" ? "Open Team Sheet" : "Closed Sheet (Species Only)";

    const yourWrap = $("preview-your-team");
    yourWrap.innerHTML = "";
    b.human_team.forEach((m, i) => {
      const slotNum = i + 1;
      const pickIdx = state.previewOrder.indexOf(slotNum);
      const div = document.createElement("div");
      div.className = "preview-mon clickable" + (pickIdx >= 0 ? " picked" : "");
      const role = pickIdx === 0 ? "LEAD 1" : pickIdx === 1 ? "LEAD 2" : pickIdx === 2 ? "BACK 1" : pickIdx === 3 ? "BACK 2" : "";
      div.innerHTML = `
        <div>
          <div class="title">${slotNum}. ${m.species} ${m.item ? `@ ${m.item}` : ""}</div>
          <div class="meta">${m.ability || ""} · ${(m.moves || []).join(" / ")}</div>
        </div>
        ${role ? `<span class="order-pill">${role}</span>` : ""}
      `;
      div.addEventListener("click", () => {
        const idx = state.previewOrder.indexOf(slotNum);
        if (idx >= 0) {
          state.previewOrder.splice(idx, 1);
        } else if (state.previewOrder.length < 4) {
          state.previewOrder.push(slotNum);
        }
        renderPreview();
      });
      yourWrap.appendChild(div);
    });

    const oppWrap = $("preview-opp-team");
    oppWrap.innerHTML = b.opponent_sheet
      .map(
        (m, i) => `
        <div class="preview-mon">
          <div>
            <div class="title">${i + 1}. ${m.species}${m.item ? ` @ ${m.item}` : ""}</div>
            <div class="meta">${
              b.sheet_mode === "ots"
                ? `${m.ability || ""} · ${(m.moves || []).join(" / ")}`
                : "Closed team sheet — items, abilities, and moves hidden until revealed."
            }</div>
          </div>
        </div>`
      )
      .join("");

    $("preview-order-status").textContent = `Selected: ${state.previewOrder.length} / 4 (${state.previewOrder.join(", ") || "none"})`;
    $("btn-preview-submit").disabled = state.previewOrder.length !== 4 || state.busy;
  }

  function parsePublicBattleView(lines, battle) {
    // Parse strictly player-channel Showdown lines to render active Pokémon, HP bars, status & weather.
    const actives = { p1a: null, p1b: null, p2a: null, p2b: null };
    const fainted = { p1: new Set(), p2: new Set() };
    const seen = { p1: new Set(), p2: new Set() };
    const field = { weather: null, terrain: null, room: null, p1Sides: new Set(), p2Sides: new Set() };
    const prettyLog = [];

    const STAT_NAMES = { atk: "Attack", def: "Defense", spa: "Sp. Atk", spd: "Sp. Def", spe: "Speed", accuracy: "Accuracy", evasion: "Evasion" };

    const parseCond = (condStr) => {
      if (!condStr) return { hpPct: 100, hpText: "100%", status: "", fainted: false };
      if (condStr.startsWith("0 fnt")) return { hpPct: 0, hpText: "FNT", status: "fnt", fainted: true };
      const [hpRaw, status = ""] = condStr.trim().split(" ");
      const hpPart = hpRaw.replace(/[gy]$/i, "");
      if (hpPart.includes("/")) {
        const [cur, max] = hpPart.split("/").map(Number);
        const p = max > 0 ? Math.max(0, Math.min(100, (100 * cur) / max)) : 0;
        const pctLabel = max === 100 ? `${cur}%` : `${cur}/${max}`;
        return { hpPct: p, hpText: pctLabel, status, fainted: cur <= 0 };
      }
      return { hpPct: 100, hpText: hpPart, status, fainted: false };
    };

    const slotOf = (ident) => {
      const m = /^(p[12][ab]): (.+)$/.exec(String(ident || "").trim());
      return m ? { slot: m[1], side: m[1].slice(0, 2), nick: m[2] } : null;
    };

    const nameOf = (ident) => {
      const who = slotOf(ident);
      if (who && actives[who.slot]) {
        return `${actives[who.slot].species} (${who.side === "p1" ? "You" : "Bot"})`;
      }
      return ident || "";
    };

    for (const raw of lines || []) {
      if (!raw || raw[0] !== "|") continue;
      const p = raw.split("|");
      const cmd = p[1];
      if (cmd === "turn") {
        prettyLog.push({ kind: "turn", text: `— Turn ${p[2]} —` });
      } else if (cmd === "switch" || cmd === "drag" || cmd === "replace") {
        const who = slotOf(p[2]);
        if (who) {
          const species = (p[3] || "").split(",")[0];
          const cond = parseCond(p[4]);
          actives[who.slot] = { species, nick: who.nick, ...cond };
          seen[who.side].add(species);
          prettyLog.push({ kind: "normal", text: `${who.side === "p1" ? "You" : "Bot"} sent out ${species} (${who.slot.toUpperCase()}).` });
        }
      } else if (cmd === "detailschange" || cmd === "-mega") {
        const who = slotOf(p[2]);
        if (who && actives[who.slot]) {
          const sp = cmd === "detailschange" ? (p[3] || "").split(",")[0] : `${actives[who.slot].species}-Mega`;
          actives[who.slot].species = sp;
          if (cmd === "-mega") prettyLog.push({ kind: "important", text: `${actives[who.slot].species} Mega Evolved!` });
        }
      } else if (cmd === "move") {
        const actorName = nameOf(p[2]);
        const tgt = slotOf(p[4]);
        const tgtName = tgt && actives[tgt.slot] ? ` → ${nameOf(p[4])}` : "";
        prettyLog.push({ kind: "normal", text: `${actorName} used ${p[3]}${tgtName}.` });
      } else if (cmd === "cant") {
        const reason = p[3] || "";
        const movePart = p[4] ? ` (${p[4]})` : "";
        if (reason === "flinch") {
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} flinched and couldn't move!` });
        } else if (reason === "slp") {
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} is fast asleep!` });
        } else if (reason === "par") {
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} is paralyzed! It can't move!` });
        } else if (reason === "frz") {
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} is frozen solid!` });
        } else {
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} couldn't move (${reason}${movePart}).` });
        }
      } else if (cmd === "-singleturn") {
        const eff = (p[3] || "").replace(/^move: /, "");
        prettyLog.push({ kind: "normal", text: `${nameOf(p[2])} used ${eff}!` });
      } else if (cmd === "-activate") {
        const eff = (p[3] || "").replace(/^move: /, "").replace(/^ability: /, "");
        if (eff === "Protect" || eff === "Detect" || eff === "Wide Guard" || eff === "Quick Guard") {
          prettyLog.push({ kind: "normal", text: `${nameOf(p[2])} protected itself!` });
        } else {
          prettyLog.push({ kind: "normal", text: `${nameOf(p[2])}: ${eff} activated.` });
        }
      } else if (cmd === "-fail") {
        prettyLog.push({ kind: "important", text: `But it failed! (${nameOf(p[2])})` });
      } else if (cmd === "-immune") {
        const extra = p[3] ? ` (${p[3].replace(/^\[from\] /, "")})` : "";
        prettyLog.push({ kind: "normal", text: `It doesn't affect ${nameOf(p[2])}${extra}.` });
      } else if (cmd === "-resisted") {
        prettyLog.push({ kind: "normal", text: `It's not very effective on ${nameOf(p[2])}...` });
      } else if (cmd === "-damage" || cmd === "-heal") {
        const who = slotOf(p[2]);
        if (who && actives[who.slot]) {
          const cond = parseCond(p[3]);
          Object.assign(actives[who.slot], cond);
          const from = p[4] ? ` (${p[4].replace(/^\[from\] /, "")})` : "";
          prettyLog.push({
            kind: "normal",
            text: `${nameOf(p[2])} ${cmd === "-heal" ? "healed to" : "HP →"} ${cond.hpText}${from}`,
          });
        }
      } else if (cmd === "-boost" || cmd === "-unboost") {
        const stat = STAT_NAMES[p[3]] || p[3];
        const verb = cmd === "-boost" ? `rose +${p[4]}` : `fell -${p[4]}`;
        prettyLog.push({ kind: "normal", text: `${nameOf(p[2])}'s ${stat} ${verb}!` });
      } else if (cmd === "-ability") {
        prettyLog.push({ kind: "normal", text: `[Ability] ${nameOf(p[2])}'s ${p[3]}!` });
      } else if (cmd === "-enditem") {
        const note = raw.includes("[eat]") ? "ate its" : "used up its";
        prettyLog.push({ kind: "normal", text: `${nameOf(p[2])} ${note} ${p[3]}!` });
      } else if (cmd === "-status") {
        const who = slotOf(p[2]);
        if (who && actives[who.slot]) {
          actives[who.slot].status = p[3];
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} was afflicted with ${p[3].toUpperCase()}!` });
        }
      } else if (cmd === "-curestatus") {
        const who = slotOf(p[2]);
        if (who && actives[who.slot]) {
          actives[who.slot].status = "";
          prettyLog.push({ kind: "normal", text: `${nameOf(p[2])} recovered from ${p[3].toUpperCase()}.` });
        }
      } else if (cmd === "faint") {
        const who = slotOf(p[2]);
        if (who && actives[who.slot]) {
          actives[who.slot].fainted = true;
          actives[who.slot].hpPct = 0;
          actives[who.slot].hpText = "FNT";
          fainted[who.side].add(actives[who.slot].species);
          prettyLog.push({ kind: "important", text: `${nameOf(p[2])} fainted!` });
        }
      } else if (cmd === "-weather") {
        const w = p[2] === "none" ? null : p[2];
        if (w !== field.weather && !raw.includes("[upkeep]")) {
          prettyLog.push({ kind: "important", text: w ? `Weather changed to ${w}.` : "The weather cleared." });
        }
        field.weather = w;
      } else if (cmd === "-sidestart" || cmd === "-sideend") {
        const isP1 = String(p[2] || "").startsWith("p1");
        const eff = (p[3] || "").replace(/^move: /, "");
        const set = isP1 ? field.p1Sides : field.p2Sides;
        if (cmd === "-sidestart") set.add(eff);
        else set.delete(eff);
        prettyLog.push({
          kind: "important",
          text: `${isP1 ? "Your" : "Bot's"} ${eff} ${cmd === "-sidestart" ? "started!" : "ended."}`,
        });
      } else if (cmd === "-fieldstart") {
        const eff = (p[2] || "").replace(/^move: /, "");
        if (eff.includes("Terrain")) field.terrain = eff;
        if (eff.includes("Trick Room")) field.room = "Trick Room";
        prettyLog.push({ kind: "important", text: `Field effect started: ${eff}` });
      } else if (cmd === "-fieldend") {
        const eff = (p[2] || "").replace(/^move: /, "");
        if (eff.includes("Terrain")) field.terrain = null;
        if (eff.includes("Trick Room")) field.room = null;
        prettyLog.push({ kind: "normal", text: `Field effect ended: ${eff}` });
      } else if (cmd === "-supereffective") {
        prettyLog.push({ kind: "important", text: `It's super effective on ${nameOf(p[2])}!` });
      } else if (cmd === "-crit") {
        prettyLog.push({ kind: "important", text: `A critical hit on ${nameOf(p[2])}!` });
      } else if (cmd === "-miss") {
        prettyLog.push({ kind: "normal", text: `${nameOf(p[2])}'s attack missed!` });
      } else if (cmd === "win") {
        const humanWon = p[2] === "p1" || p[2] === "Player 1";
        prettyLog.push({ kind: "win", text: `Winner: ${humanWon ? "You" : battle.model_version}` });
      } else if (cmd === "tie") {
        prettyLog.push({ kind: "win", text: "Match ended in a draw." });
      } else if (cmd === "message") {
        prettyLog.push({ kind: "important", text: p[2] });
      }
    }
    return { actives, fainted, seen, field, prettyLog };
  }

  function renderMonCard(mon, label) {
    if (!mon) {
      return `<div class="mon-card fainted"><div class="mc-top"><span>${label}</span><span class="sub">Empty</span></div></div>`;
    }
    const cls = mon.hpPct <= 25 ? "low" : mon.hpPct <= 50 ? "mid" : "";
    return `
      <div class="mon-card ${mon.fainted ? "fainted" : ""}">
        <div class="mc-top">
          <span>${mon.species}</span>
          <span>${mon.status ? `<span class="status-tag">${mon.status}</span> ` : ""}<span class="mono">${mon.hpText}</span></span>
        </div>
        <div class="hp-bar-bg"><div class="hp-bar-fill ${cls}" style="width:${mon.hpPct.toFixed(1)}%"></div></div>
        <div class="sub">${label}</div>
      </div>`;
  }

  function humanizeSlotChoice(token, req, slotIdx) {
    if (!req) return token;
    if (token === "pass") return "Pass / No Action";
    if (token.startsWith("switch ")) {
      const idx = Number(token.split(" ")[1]) - 1;
      const mon = req.side && req.side.pokemon && req.side.pokemon[idx];
      if (mon) {
        const sp = (mon.details || "").split(",")[0];
        return `Switch → ${sp} (${mon.condition})`;
      }
      return token;
    }
    if (token.startsWith("move ")) {
      const parts = token.split(" ");
      const mIdx = Number(parts[1]) - 1;
      const act = req.active && req.active[slotIdx];
      const moveObj = act && act.moves && act.moves[mIdx];
      const moveName = moveObj ? `${moveObj.move} (${moveObj.pp}/${moveObj.maxpp})` : `Move ${parts[1]}`;
      let suffix = "";
      for (const extra of parts.slice(2)) {
        if (extra === "mega") suffix += " [MEGA]";
        else if (extra === "+1") suffix += " → Foe Left";
        else if (extra === "+2") suffix += " → Foe Right";
        else if (extra === "-1") suffix += " → Ally Left";
        else if (extra === "-2") suffix += " → Ally Right";
        else suffix += ` ${extra}`;
      }
      return `${moveName}${suffix}`;
    }
    return token;
  }

  function renderArena() {
    const b = state.battle;
    $("arena-turn").textContent = b.status === "terminal" ? `Final · Turn ${b.turn}` : `Turn ${b.turn}`;
    $("arena-sheet").textContent = b.sheet_mode.toUpperCase();
    $("arena-battle-id").textContent = b.battle_id;
    $("opp-model-name").textContent = b.model_version;

    const parsed = parsePublicBattleView(b.public_log, b);
    $("opp-actives").innerHTML =
      renderMonCard(parsed.actives.p2a, "Foe Left (+1)") + renderMonCard(parsed.actives.p2b, "Foe Right (+2)");
    $("own-actives").innerHTML =
      renderMonCard(parsed.actives.p1a, "Your Left (-1)") + renderMonCard(parsed.actives.p1b, "Your Right (-2)");
    $("opp-bench-balls").textContent = `KO'd: ${parsed.fainted.p2.size} / 4`;
    $("own-bench-balls").textContent = `KO'd: ${parsed.fainted.p1.size} / 4`;

    const eff = [];
    if (parsed.field.weather) eff.push(`Weather: ${parsed.field.weather}`);
    if (parsed.field.terrain) eff.push(`Terrain: ${parsed.field.terrain}`);
    if (parsed.field.room) eff.push(parsed.field.room);
    for (const s of parsed.field.p1Sides) eff.push(`Your ${s}`);
    for (const s of parsed.field.p2Sides) eff.push(`Bot ${s}`);
    $("field-effects").innerHTML = eff.map((e) => `<span class="badge accent">${e}</span>`).join("");

    // Public log
    const logEl = $("battle-log");
    logEl.innerHTML = parsed.prettyLog
      .map((l) => `<div class="log-line ${l.kind === "turn" ? "log-turn" : l.kind === "important" ? "log-important" : l.kind === "win" ? "log-win" : ""}">${l.text}</div>`)
      .join("");
    logEl.scrollTop = logEl.scrollHeight;

    // Opponent sheet reference
    $("arena-opp-sheet").innerHTML = b.opponent_sheet
      .map(
        (m) => `<div class="mini-sheet-row"><strong>${m.species}</strong>${m.item ? ` @ ${m.item}` : ""}${
          b.sheet_mode === "ots" ? `<div class="sub">${m.ability || ""} · ${(m.moves || []).join(" / ")}</div>` : ""
        }</div>`
      )
      .join("");

    // Terminal vs Active controls
    if (b.status === "terminal" || b.phase === "terminal") {
      clearActiveSession();
      $("controls-panel").classList.add("hidden");
      $("result-panel").classList.remove("hidden");
      $("btn-forfeit").disabled = true;
      const headline =
        b.winner === "human"
          ? "Victory! You defeated the self-play bot."
          : b.winner === "bot"
          ? "Defeat — the self-play bot won."
          : b.winner === "draw"
          ? "Draw!"
          : "Battle Closed (Abandoned)";
      $("result-headline").textContent = headline;
      $("result-summary").textContent = `Outcome: ${b.winner} · Reason: ${b.terminal_reason} · Turns: ${b.turn} · Bot latency (last turn): ${b.last_bot_ms} ms`;
      $("link-replay").href = `${API_BASE}/api/battles/${b.battle_id}/replay`;
      return;
    }

    $("controls-panel").classList.remove("hidden");
    $("result-panel").classList.add("hidden");
    $("btn-forfeit").disabled = false;
    renderTurnControls(b);
  }

  function renderTurnControls(b) {
    const ui = b.ui || {};
    const opts = ui.joint_options || [];
    const req = ui.active_request || null;
    $("controls-heading").textContent =
      ui.phase === "switch" ? "Forced Replacement — Select Switch-In" : "Choose Your Turn Orders";

    const slot0Choices = Array.from(new Set(opts.map((o) => o.slots[0])));
    if (!slot0Choices.includes(state.selectedSlot0)) {
      state.selectedSlot0 = slot0Choices.length === 1 ? slot0Choices[0] : null;
    }

    const compatOpts = state.selectedSlot0
      ? opts.filter((o) => o.slots[0] === state.selectedSlot0)
      : opts;
    const slot1Choices = Array.from(new Set(compatOpts.map((o) => o.slots[1]).filter(Boolean)));
    if (!slot1Choices.includes(state.selectedSlot1)) {
      state.selectedSlot1 = slot1Choices.length === 1 ? slot1Choices[0] : null;
    }

    const matched = opts.find(
      (o) => o.slots[0] === state.selectedSlot0 && (o.slots.length === 1 || o.slots[1] === state.selectedSlot1)
    );

    const wrap = $("slot-controls");
    wrap.innerHTML = "";

    const renderSlotBox = (slotIdx, title, choices, currentVal, onSelect) => {
      const box = document.createElement("div");
      box.className = "slot-box";
      box.innerHTML = `<h4>${title}</h4>`;
      const list = document.createElement("div");
      list.className = "choice-list";
      choices.forEach((tok) => {
        const btn = document.createElement("button");
        const isSwitch = tok.startsWith("switch ");
        const isMega = tok.includes(" mega");
        btn.className =
          "choice-btn" +
          (tok === currentVal ? " active" : "") +
          (isSwitch ? " switch-btn" : "") +
          (isMega ? " mega-btn" : "");
        btn.textContent = humanizeSlotChoice(tok, req, slotIdx);
        btn.addEventListener("click", () => {
          onSelect(tok);
          renderTurnControls(state.battle);
        });
        list.appendChild(btn);
      });
      box.appendChild(list);
      wrap.appendChild(box);
    };

    const s0Name = req && req.side && req.side.pokemon && req.side.pokemon[0] ? req.side.pokemon[0].details.split(",")[0] : "Slot 1";
    const s1Name = req && req.side && req.side.pokemon && req.side.pokemon[1] ? req.side.pokemon[1].details.split(",")[0] : "Slot 2";

    renderSlotBox(0, `Left Slot (${s0Name})`, slot0Choices, state.selectedSlot0, (val) => {
      state.selectedSlot0 = val;
    });
    if (slot1Choices.length > 0) {
      renderSlotBox(1, `Right Slot (${s1Name})`, slot1Choices, state.selectedSlot1, (val) => {
        state.selectedSlot1 = val;
      });
    }

    $("chosen-command-preview").textContent = matched
      ? `Ready: ${matched.body}`
      : "Select a legal action for each active slot.";
    $("btn-submit-turn").disabled = !matched || state.busy;
    $("btn-submit-turn").dataset.cmdIndex = matched ? String(matched.index) : "";
  }

  function applyBattleState(battle) {
    state.battle = battle;
    state.selectedSlot0 = null;
    state.selectedSlot1 = null;
    if (battle.rejection_notice) showError(battle.rejection_notice);
    else showError("");

    if (battle.phase === "preview" && battle.status === "active") {
      setScreen("preview");
      renderPreview();
    } else {
      setScreen("arena");
      renderArena();
    }
  }

  async function refreshScoreboard() {
    state.scoreboard = await api("/api/scoreboard");
    renderScoreboard();
  }

  async function init() {
    try {
      const [cfg, sb] = await Promise.all([api("/api/config"), api("/api/scoreboard")]);
      state.config = cfg;
      state.scoreboard = sb;
      $("badge-reg").textContent = `Reg ${cfg.regulation}`;
      $("badge-model").textContent = cfg.models[0].model_version;
      $("badge-fmt").textContent = cfg.format_id;
      $("policy-text").textContent = cfg.disconnect_policy.rule_text;
      renderScoreboard();
      renderTeamPicker();

      // Check for resumable active battle in localStorage (page refresh recovery!)
      const saved = loadActiveSession();
      if (saved && saved.battleId && saved.playerToken) {
        state.battleId = saved.battleId;
        state.playerToken = saved.playerToken;
        try {
          const existing = await api(`/api/battles/${saved.battleId}`);
          if (existing.status === "active") {
            $("resume-meta").textContent = ` · ${existing.battle_id} (${existing.sheet_mode.toUpperCase()}, Turn ${existing.turn})`;
            $("resume-banner").classList.remove("hidden");
            state.battle = existing;
          } else {
            clearActiveSession();
          }
        } catch {
          clearActiveSession();
        }
      }
    } catch (err) {
      const target = API_BASE || window.location.origin;
      const hint =
        window.location.protocol === "file:" || target.includes("127.0.0.1") || target.includes("localhost")
          ? " Make sure the local server is running (double-click scripts\\start_exhibition.bat or run from C:\\Projects\\Fun\\PokemonChampBot: C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe scripts/run_exhibition_server.py), then open http://127.0.0.1:8787 or refresh this page."
          : "";
      showError(`Could not reach exhibition battle service (${target}): ${err.message}.${hint}`);
    }
  }

  // Event bindings
  $("btn-toggle-scoreboard").addEventListener("click", () => {
    $("scoreboard-panel").classList.toggle("hidden");
  });

  $("btn-home").addEventListener("click", async () => {
    await refreshScoreboard();
    setScreen("picker");
  });

  $("btn-resume").addEventListener("click", () => {
    $("resume-banner").classList.add("hidden");
    if (state.battle) applyBattleState(state.battle);
  });

  $("btn-discard-saved").addEventListener("click", () => {
    clearActiveSession();
    $("resume-banner").classList.add("hidden");
  });

  $("btn-start-battle").addEventListener("click", async () => {
    if (!state.selectedTeamId || state.busy) return;
    state.busy = true;
    $("btn-start-battle").disabled = true;
    showError("");
    try {
      const sheetMode = document.querySelector('input[name="sheet"]:checked').value;
      const res = await api("/api/battles", {
        method: "POST",
        body: { team_id: state.selectedTeamId, sheet_mode: sheetMode },
      });
      state.battleId = res.battle.battle_id;
      state.playerToken = res.player_token;
      state.previewOrder = [];
      saveActiveSession(state.battleId, state.playerToken);
      $("resume-banner").classList.add("hidden");
      applyBattleState(res.battle);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
      $("btn-start-battle").disabled = !state.selectedTeamId;
    }
  });

  $("btn-preview-clear").addEventListener("click", () => {
    state.previewOrder = [];
    renderPreview();
  });

  $("btn-preview-submit").addEventListener("click", async () => {
    if (state.previewOrder.length !== 4 || state.busy) return;
    state.busy = true;
    $("btn-preview-submit").disabled = true;
    try {
      const next = await api(`/api/battles/${state.battleId}/action`, {
        method: "POST",
        body: {
          decision_id: state.battle.ui.decision_id,
          order: state.previewOrder.map((x) => x - 1),
        },
      });
      applyBattleState(next);
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
      $("btn-preview-submit").disabled = state.previewOrder.length !== 4;
    }
  });

  $("btn-submit-turn").addEventListener("click", async () => {
    const idxStr = $("btn-submit-turn").dataset.cmdIndex;
    if (!idxStr || state.busy) return;
    state.busy = true;
    $("btn-submit-turn").disabled = true;
    try {
      const next = await api(`/api/battles/${state.battleId}/action`, {
        method: "POST",
        body: {
          decision_id: state.battle.ui.decision_id,
          command_index: Number(idxStr),
        },
      });
      applyBattleState(next);
      if (next.status === "terminal") await refreshScoreboard();
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
    }
  });

  $("btn-refresh-sync").addEventListener("click", async () => {
    if (!state.battleId) return;
    try {
      const synced = await api(`/api/battles/${state.battleId}`);
      applyBattleState(synced);
    } catch (err) {
      showError(err.message);
    }
  });

  $("btn-forfeit").addEventListener("click", async () => {
    if (!state.battleId || state.busy) return;
    if (!window.confirm("Forfeit this exhibition battle? Valid forfeits count as an adjudicated bot win.")) return;
    state.busy = true;
    try {
      const ended = await api(`/api/battles/${state.battleId}/forfeit`, { method: "POST", body: {} });
      applyBattleState(ended);
      await refreshScoreboard();
    } catch (err) {
      showError(err.message);
    } finally {
      state.busy = false;
    }
  });

  $("btn-play-again").addEventListener("click", async () => {
    await refreshScoreboard();
    setScreen("picker");
  });

  init();
})();
