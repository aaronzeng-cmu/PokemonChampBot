"""Explicit UI field paths for passive capture; no gameplay-object traversal."""
PREFIX = 'PKB.Battle.UserInterface.'
FIELDS = {
    'BattleUIHub': [f'<{name}>k__BackingField' for name in (
        'HistoryContainer', 'HeadUpDisplayManager', 'BattleTopManager', 'BattleMoveBtnManager',
        'BattleInfomationManager', 'ChangePokemonManager', 'SubAnnounceManager',
        'BattleHistoryManager', 'BattleTargetUiCanvas', 'ConnectionWaitManager')],
    'BattleCanvasBase': ['<IsActiveController>k__BackingField', '_animModule'],
    'BattleUIAnimSequencerModule': ['<IsPlayAnimation>k__BackingField', '_currentState'],
    'BattleUITweenController': ['<IsPlayAnimation>k__BackingField', '_currentState', '_currentTime'],
    'BattleTopManager': ['<PlayerPoke>k__BackingField', '_commandListHandle'],
    'BattleMoveBtnManager': ['_battleMoveButtons', '_battleMoveInfo', '_specialBtnManager',
                             '_playerPoke', '_selectMoveIndex', '_lastBtnIndex', '_activeButton'],
    'BattleMoveButtons': ['_battleMoveBtns'],
    'BattleMoveBtn': ['Name', 'CurrentPowerPoint', 'MaxPowerPoint', 'Effective', '_index', 'TypeIcon'],
    'BattleMoveInfo': ['Name', 'Power', 'Accuracy', 'Description', 'Scope', '<IsOpen>k__BackingField'],
    'BattleMoveIcon': ['_pokeTypeIcon'],
    'BattleInfomationManager': ['_battleInfomationTabs', '_battleInfomationBufs',
        '_battleInfomationEffects', '_battleInfomationPoke', '_activeButton', '_tabHandle'],
    'BattleInfomationPoke': ['Name', '_conditionText', '_abilityText', '_itemText',
        'CurrentHitPoint', 'MaxHitPoint', '_battleInfomationType'],
    'BattleInfomationTab': ['<Index>k__BackingField', '<BattlePokemon>k__BackingField'],
    'BattleInfomationType': ['_pokeTypeIcon'],
    'BattleInfomationBuf': ['_type', '_rateText'],
    'BattleInfomationEffectList': ['_descText', '_poke'],
    # Runtime-created rows. Saved Battle Screen graphs have zero instances;
    # native remaining-turn capture is shelved until a different UI is found.
    'BattleInfomationItem': ['_titleText', '_turnText', '_pokemonData',
                             '<Index>k__BackingField', '<Param>k__BackingField',
                             '<EffectData>k__BackingField'],
    # Player HUD only. Enemy collection is omitted so HeadUpItemBase._pokemon
    # cannot expand opposing PokemonData through this graph.
    'HeadUpDisplayManager': ['_playerheadUpDisplayItems'],
    'HeadUpDisplayItem': ['<Manager>k__BackingField', '<IsDisplay>k__BackingField'],
    'HeadUpItemBase': ['_pokemon', '_isPlaying', 'Name', 'CurrentHitPoint', 'MaxHitPoint'],
    'SubAnnounceManager': ['_subAnnounceItems', '_infomationSub'],
    'SubAnnounceItem': ['Description', 'AfterDescription', '_controller'],
    # Persistent field/side-effect banner plus selector contents. Item rows are
    # instantiated at runtime; EffectList itself has no serialized item list.
    'InfomationSub': ['_titleText', '_turnText', '_isWorldEffect', '_isPlayerEffect',
                      '_isEnemyEffect', '_displayParam', '_isOpen', '_dataSelector'],
    'ContentSelectModule`1': ['_contentArray', '_selectIndex', '_maxIndex',
                              '_latestValidIndex'],
    'BattleTargetUiCanvas': ['_battleTargetUiButtons', '_myselfIndex', '_currentMove', '_pokemonData'],
    'BattleTargetUiButton': ['_pokeName', '_conditionText', '_hpText', '_hpMaxText',
        '_hpRateText', '_moveName', '_effectiveText', '<TargetIndex>k__BackingField',
        '<BattlePokemon>k__BackingField'],
    'BattleHistoryManager': ['_turnText', '_selectTurn', '_battleHistoryScrollCtr'],
    'BattleHistoryScrollController': ['_createItemList', '_dataList'],
    'BattleHistoryScrollItem': ['_labelText', '_tagText', '_mainText', '<BattleHistoryData>k__BackingField'],
    'BattleHistoryData': ['_historyContent'],
    'HistoryContainer': ['_historyData', '_lastTurnNumber'],
    'HistoryFactory': ['_historyContainer', '_contentList', '_currentTurnNo'],
    'HistoryContentCommon': ['_playerSide', '_pokeNo', '_form', '_gender', '_isShiny',
                             '_nickName', '_textData', '_battleHistoryDataType'],
    'HistoryContentHp': ['_playerSide', '_pokeNo', '_form', '_gender', '_isShiny',
                         '_textData', '_beforeHp', '_afterHp'],
    'HistoryContentMoveStart': ['_playerSide', '_pokeNo', '_form', '_gender', '_isShiny',
                                '_nickName', '_textData'],
    'HistoryContentAbilityChange': ['_playerSide', '_pokeNo', '_form', '_gender', '_isShiny',
                                    '_textData', '_beforeAbility', '_afterAbility'],
    'ChangePokemonManager': ['<PlayerPokePos>k__BackingField', '_changeTiming',
                             '_isConsecutiveSelect', '_playerPokePlates', '_selectErrorCodes',
                             '_changeOverView', '_contextMenu', '_pokePlatesHandle'],
    'ChangeOverView': ['<IsOpen>k__BackingField', '_pokemon'],
    'PlayerPokePlate': ['Name', 'CurrentHitPoint', 'MaxHitPoint', '<Index>k__BackingField',
                       '<BattlePokemon>k__BackingField'],
    'SpecialBtnManager': ['_megaBtn', '<IsActive>k__BackingField'],
    'SpecialBtn_Mega': ['<IsSwitchOn>k__BackingField'],
}
CAPTURE_FIELDS = {PREFIX + key: value for key, value in FIELDS.items()}
CAPTURE_FIELDS.update({
    'PKBUI.CommonUI.ContextMenu': ['_currentIndex', '_activeButtonsCount',
        '<currentContextMenuLabel>k__BackingField', '<selectIndex>k__BackingField',
        '_currentButtonNum', '_isInputEnabled'],
    'UI.CommonScripts.PokeTypeIcon': ['_type0', '_type1'],
    'System.Collections.Generic.List`1': ['_items', '_size', '_version'],
    # HistoryContainer._historyData is a Dictionary on build 1.2.1/3796.  Its
    # bookkeeping and entries-array reference are safe capture diagnostics; the
    # generic Entry value layout remains opaque until live evidence establishes
    # its stride and value type.
    'System.Collections.Generic.Dictionary`2': [
        '_entries', '_count', '_freeCount', '_version'
    ],
    PREFIX + 'Button.BattleButton': ['<Select>k__BackingField'],
    PREFIX + 'Button.BattleButtonSelector': ['_activeHandle'],
    PREFIX + 'Button.ButtonSelectProcessor': ['_button', '_isInteractable', '<State>k__BackingField'],
    '.TabSelectProcessor': ['_isActivatable'],
    # Concrete selection processors carry the player-Pokemon back-reference.
    # This is used only to validate UI ownership joins; it is not a legality bit.
    '.MegaSelectProcessor': ['_pokemon'],
    '.PokePlateSelectProcessor': ['_pokemon'],
    '.PokemonData': ['<UniqueID>k__BackingField', '<ItemMdId>k__BackingField',
        '<AbilityMdId>k__BackingField', '<LastAbilityMdId>k__BackingField',
        '<GroupIndex>k__BackingField', '<TeamInf>k__BackingField',
        '<RegistedPosInf>k__BackingField', '<MaxHp>k__BackingField',
        '<NowHPValue>k__BackingField', '<RawHpRatio>k__BackingField',
        '<RankAtk>k__BackingField', '<RankDef>k__BackingField',
        '<RankSpAtk>k__BackingField', '<RankSpDef>k__BackingField',
        '<RankSpd>k__BackingField', '<RankAccuracy>k__BackingField',
        '<RankEvasion>k__BackingField', '<RankCritical>k__BackingField',
        '_arrayMoveSlot', '<IsFainting>k__BackingField', '<IsNeedChange>k__BackingField',
        '<IsMoveSelectAuto>k__BackingField', '<IsChangeSelectLock>k__BackingField',
        '<ChangeSelecLockExecuteKind>k__BackingField',
        '<ChangeSelecLockDataKind>k__BackingField', '<ChangeSelecLockDataMdId>k__BackingField',
        '<CanMega>k__BackingField', '<IsMegaLock>k__BackingField', '<IsMegaMode>k__BackingField',
        '<PokemonType01>k__BackingField', '<PokemonType02>k__BackingField',
        '<PokeTypeEx>k__BackingField', '<ExTypeCause>k__BackingField',
        '<StatusCondition>k__BackingField', '<SelectionOrder>k__BackingField',
        '<IsSubstitute>k__BackingField',
        '<IsPokeIllusion>k__BackingField',
        '<IsPokeIllusionGetCaught>k__BackingField',
        'IsEnterField',
        '<LastRawHpRatio>k__BackingField',
        '<LastHpRatio>k__BackingField',
        '_arrayDefaultMoveSlot',
        '<VolatileEffectManagement>k__BackingField',
        '<FieldEffectManagement>k__BackingField'],
    '.MoveSlotData': ['<NowPP>k__BackingField', '<MaxPP>k__BackingField',
        '<IsLock>k__BackingField', '<LockExecuteKind>k__BackingField',
        '<LockDataKind>k__BackingField', '<LockDataMdId>k__BackingField',
        '<MdId>k__BackingField', '<SlotIndex>k__BackingField',
        '<SelectPositionList>k__BackingField', '<TypeMatchesList>k__BackingField',
        '<Target>k__BackingField', '_moveType', '_overwriteMoveType'],
    'PKB.Battle.SelectPosition': ['_selected'],
    # Enum arrays are captured as bounded inline one-byte values by the native
    # reader.  An empty field list selects the type without traversing members.
    'PKB.Battle.SelectErrorCode': [],
    # Battle-state EffectData (empty namespace), not Effect.EffectData VFX.
    # SourcePokemonData is a join key only. The walker never marks it
    # player-owned, so opponent sources stay opaque object IDs.
    '.EffectData': ['MdId', 'LifeSpanTurn', 'ElapsedTurn', 'StepOrCount',
                    'ExKind', 'ExKindID', 'TargetExKind', 'TargetExKindID',
                    'SourcePokemonData'],
    '.EffectManagement': ['EffectList'],
    '.WorldData': [
        '<CurrentWeatherId>k__BackingField',
        '<CurrentWeatherIifeSpanTurn>k__BackingField',
        '<CurrentWeatherElapsedTurn>k__BackingField',
        '<FieldEffectManagement>k__BackingField',
        '<GameElapsedTurns>k__BackingField',
        '<BattleRule>k__BackingField',
        '_arraySide',
    ],
    'PKB.Battle.BattleUserData': [
        '<World>k__BackingField',
        '<LocalPlayerTeamIndex>k__BackingField',
        '_listTeamData',
        '<BattleType>k__BackingField',
        '<BattleRule>k__BackingField',
        '<EntryPokemonUniqueIds>k__BackingField',
        'IsReplayMode',
        '<IsSpectatorsMode>k__BackingField',
    ],
    # Static singleton only. Instance has no reviewed BattleUserData field;
    # the live reader records the pointee class before following it.
    'PKB.Battle.BattleLocalUserData': ['_battleLocalUserData'],
    'PKB.Battle.BattleScene': ['_cmdProductManager'],
    # Reciprocal scene ownership. DuplicateBattleUserData is conflict
    # evidence only and is never a capture or root field.
    'PKB.Battle.CmdProductManager': ['<BattleScene>k__BackingField'],
    '.SideData': [
        '<SideIndex>k__BackingField',
        '<FieldEffectManagement>k__BackingField',
        '_arrayPosition',
    ],
    '.PositionData': [
        '<PosInf>k__BackingField',
        '<RegistedPokemon>k__BackingField',
        '<LastRegistedPokemon>k__BackingField',
        '<FieldEffectManagement>k__BackingField',
    ],
    # Battle roster TeamData only. IsLocalPlayer is peeked before expanding
    # _arrayPoke / _arrayEntryPoke so opponent PokemonData stays opaque.
    '.TeamData': [
        '<IsLocalPlayer>k__BackingField',
        '<TeamIndex>k__BackingField',
        '_arrayPoke',
        '_arrayEntryPoke',
        '<PokemonOrders>k__BackingField',
        '<PokeIllusionLastTeamGroupIndex>k__BackingField',
        '<IsSelectedEntryPokemon>k__BackingField',
        '_isWaitActionThisTurn',
        '<BattleRule>k__BackingField',
    ],
})
