/* Preview-only public identity capture. This never uses the generic graph walker.
 * The caller provides a typed field reader; only the explicit paths below may
 * dereference a PokemonData object. Numeric meanings require a separate review.
 */
function createPreviewIdentityReader(io) {
    let generation = 0, opened = false, previous = "", lastEmission = "";
    const policy = "preview_ui_identity_v1";
    function gate() {
        const hub = io.hub();
        const manager = io.ref(hub, "PKB.Battle.UserInterface.BattleUIHub", "<BattleSelectionManager>k__BackingField");
        io.assertType(manager, "PKB.Battle.UserInterface.SelectionManager");
        if (!io.bool(manager, "PKB.Battle.UserInterface.BattleCanvasBase", "<IsActiveController>k__BackingField")) return null;
        const animation = io.ref(manager, "PKB.Battle.UserInterface.BattleCanvasBase", "_animModule");
        if (io.bool(animation, "PKB.Battle.UserInterface.BattleUIAnimSequencerModule", "<IsPlayAnimation>k__BackingField")) return null;
        const prompt = io.label(manager, "PKB.Battle.UserInterface.SelectionManager", "_helpMessageText");
        if (!/select[\s\S]*to send into battle/i.test(prompt)) return null;
        return {hub, manager, token: String(hub) + "/" + String(manager)};
    }
    function capture() {
        const start = gate();
        if (!start) return null;
        const enemy = io.ref(start.manager, "PKB.Battle.UserInterface.SelectionManager", "_selectionEnemy");
        const collection = io.ref(enemy, "PKB.Battle.UserInterface.SelectionEnemy", "_selectionEnemyItems");
        const items = io.items(collection, "SelectionEnemyItem", 6);
        if (items.length !== 6) throw new Error("Preview requires six visible roster rows");
        function rowGate(slot, item) {
            const current = gate();
            if (!current || current.token !== start.token) throw new Error("Preview closed during identity read");
            const currentEnemy = io.ref(current.manager, "PKB.Battle.UserInterface.SelectionManager", "_selectionEnemy");
            const currentCollection = io.ref(currentEnemy, "PKB.Battle.UserInterface.SelectionEnemy", "_selectionEnemyItems");
            if (String(currentEnemy) !== String(enemy) || String(currentCollection) !== String(collection))
                throw new Error("Preview roster owner changed");
            const currentItems = io.items(currentCollection, "SelectionEnemyItem", 6);
            if (currentItems.length !== 6 || String(currentItems[slot]) !== String(item))
                throw new Error("Preview row changed");
        }
        const rows = items.map((item, slot) => {
            // Recheck BEFORE every opponent dereference, as well as after the read.
            rowGate(slot, item);
            io.assertType(item, "PKB.Battle.UserInterface.SelectionEnemyItem");
            // Opponent rows inherit EnemyItemBase, NOT the player's SelectionItem.
            // They have no Name/_manager fields. Ownership is the verified public
            // preview collection; no opponent team array needs to be traversed.
            const pokemon = io.ref(item, "PKB.Battle.UserInterface.EnemyItemBase", "_pokemonData");
            io.assertType(pokemon, ".PokemonData");
            if (io.describeIdentityLayout) io.describeIdentityLayout(pokemon);
            // UIViewData is an inline value type. Never follow ApiUserPokemonParam,
            // MatchingViewData, BaseViewData, moves, stats, ability, or held item.
            const view = io.inline(pokemon, ".PokemonData", "UIViewData", ".ViewData");
            function identityInt(field) {
                rowGate(slot, item);
                if (String(io.ref(item, "PKB.Battle.UserInterface.EnemyItemBase", "_pokemonData")) !== String(pokemon))
                    throw new Error("Preview row Pokemon changed");
                return io.int(view, ".ViewData", field, true);
            }
            const personalId = identityInt("PersonalId");
            const form = identityInt("FormNo");
            const gender = identityInt("Gender");
            if (personalId < 1 || personalId > 100000 || form < 0 || form > 255 || gender < 0 || gender > 255)
                throw new Error("Preview identity outside bounds");
            rowGate(slot, item);
            if (String(io.ref(item, "PKB.Battle.UserInterface.EnemyItemBase", "_pokemonData")) !== String(pokemon))
                throw new Error("Preview row Pokemon changed");
            return {slot, personal_id: personalId, form, gender};
        });
        const after = gate();
        if (!after || after.token !== start.token) throw new Error("Preview closed during capture");
        return {token: start.token, rows};
    }
    return function poll() {
        try {
            const result = capture();
            if (!result) {
                if (opened) io.emit("preview_identity_closed", {capture_policy: policy, generation});
                opened = false; previous = ""; lastEmission = "";
                return;
            }
            const serialized = JSON.stringify(result);
            if (!opened) {
                opened = true; generation++;
                // A preceding layout error is not a previously emitted roster.
                // Do not count recovery as a second preview generation.
                lastEmission = "";
                io.emit("preview_identity_opened", {capture_policy: policy, generation});
            }
            // Only two consecutive identical samples settle a preview roster.
            if (serialized !== previous) {
                if (lastEmission) {
                    generation++;
                    io.emit("preview_identity_opened", {capture_policy: policy, generation});
                }
                previous = serialized; lastEmission = "";
                return;
            }
            if (serialized !== lastEmission) {
                io.emit("preview_identity_candidate", {capture_policy: policy, generation,
                    preview_active: true, settled: true, rows: result.rows});
                lastEmission = serialized;
            }
        } catch (error) {
            // An interrupted read must never preserve a partially read roster.
            if (opened || lastEmission !== String(error)) io.emit("preview_identity_unavailable", {
                capture_policy: policy, generation, reason: String(error)});
            opened = false; previous = ""; lastEmission = String(error);
        }
    };
}
