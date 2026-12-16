export function effectiveness(moveType, defenderTypes, dex, { abilityId = null, abilityKnown = false } = {}) {
  if (moveType == null) return null;
  if (abilityKnown && dex.immunity_abilities[abilityId] === moveType) return 0;
  const row = dex.type_chart[moveType];
  return defenderTypes.reduce((factor, type) => factor * (row?.[type] ?? 1), 1);
}
