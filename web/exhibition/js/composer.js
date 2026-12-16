export function createComposer(ui) {
  const selected = [null, null];
  const actions = ui.slots.map(slot => new Map(slot.map(action => [action.code, action])));
  const pairs = ui.legal_pairs;

  function checkSlot(slot) {
    if (slot !== 0 && slot !== 1) throw new RangeError("Expected slot 0 or 1");
  }

  function availableCodes(slot) {
    checkSlot(slot);
    const other = 1 - slot;
    return new Set(pairs.filter(pair => selected[other] === null || pair[other] === selected[other])
      .map(pair => pair[slot]));
  }

  function options(slot) {
    const available = availableCodes(slot);
    let pass = null;
    const moves = new Map();
    const switches = [];
    for (const action of actions[slot].values()) {
      const { code } = action;
      if (!available.has(code)) continue;
      if (action.kind === "pass") pass = code;
      if (action.kind === "switch") switches.push({ rosterId: action.roster_id, code });
      if (action.kind === "move") {
        const { move_slot: moveSlot, move_id: moveId, mechanic = "none", target = 0 } = action;
        if (!moves.has(moveSlot)) moves.set(moveSlot, { moveSlot, moveId, mechanics: {} });
        const { mechanics } = moves.get(moveSlot);
        (mechanics[mechanic] ??= []).push({ target, code });
      }
    }
    return { onlyPass: pass !== null && available.size === 1, pass, moves: [...moves.values()], switches };
  }

  function commandIndex() {
    if (selected.includes(null)) return null;
    const index = pairs.findIndex(([a, b]) => a === selected[0] && b === selected[1]);
    return index < 0 ? null : index;
  }

  return {
    options,
    select(slot, code) {
      if (!availableCodes(slot).has(code)) throw new RangeError("Action is unavailable with this partner choice");
      selected[slot] = code;
    },
    clear(slot) {
      checkSlot(slot);
      selected[slot] = null;
    },
    get selection() { return [...selected]; },
    autoFill() {
      for (const slot of [0, 1]) {
        const { onlyPass, pass } = options(slot);
        if (onlyPass) selected[slot] = pass;
      }
    },
    isComplete() { return commandIndex() !== null; },
    commandIndex,
    // Codes are slot-local. Supplying the actor slot disambiguates shared codes.
    action(code, slot) {
      if (slot === undefined) return actions[0].get(code) ?? actions[1].get(code);
      checkSlot(slot);
      return actions[slot].get(code);
    },
  };
}
