"""Remaining Champions languages: exact names, events, UI and export boundaries."""
from copy import deepcopy
import gzip
import json
from string import Formatter

import pytest

from test_battle_helper_localization import qapp
from src.battle_helper.localization import LANGUAGES, canonical_name, name_catalog
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.game_language import canonical_game_row, canonical_game_text

NEW_LANGUAGES = [code for code in LANGUAGES if code not in {'en', 'zh-Hans', 'zh-Hant', 'ja'}]
CASES = {
    'es-419': [
        ('¡Garchomp enemigo usó Terremoto!', 'The opposing Garchomp used Earthquake!'),
        ('¡Milotic usó Protección!', 'Milotic used Protect!'),
        ('¡Charizard enemigo megaevolucionó en Mega-Charizard X!', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('¡Alice envió a Garchomp y Indeedee!', 'Trainer sent out Garchomp and Indeedee!'),
        ('¡Adelante, Milotic!', 'Go! Milotic!'),
        ('¡Milotic, regresa!', 'Milotic, come back!'),
        ('¡Alice retiró a Garchomp!', 'Trainer withdrew Garchomp!'),
        ('¡Indeedee enemigo se debilitó!', 'The opposing Indeedee fainted!'),
        ('¡El Ataque de Incineroar enemigo bajó mucho!', "The opposing Incineroar's Attack fell harshly!"),
        ('¡La Velocidad de Garchomp subió!', "Garchomp's Speed rose!"),
        ('¡Milotic fue envenenado!', 'Milotic was poisoned!'),
        ('¡Milotic fue gravemente envenenado!', 'Milotic was badly poisoned!'),
        ('¡Milotic fue quemado!', 'Milotic was burned!'),
        ('¡Milotic está paralizado!', 'Milotic was paralyzed!'),
        ('¡Milotic se durmió!', 'Milotic fell asleep!'),
        ('¡Milotic se despertó!', 'Milotic woke up!'),
        ('¡Milotic fue congelado!', 'Milotic was frozen solid!'),
        ('¡Milotic ya no está congelado!', 'Milotic thawed out!'),
        ('¡Milotic está confuso!', 'Milotic became confused!'),
        ('¡Milotic ya no está confuso!', 'Milotic snapped out of its confusion!'),
        ('¡Milotic sufre por el veneno!', 'Milotic is hurt by its poisoning!'),
        ('¡Milotic sufre por las quemaduras!', 'Milotic is hurt by its burn!'),
        ('¡Garchomp enemigo se protegió!', 'The opposing Garchomp protected itself!'),
        ('¡Indeedee alteró las dimensiones!', 'Indeedee twisted the dimensions!'),
        ('¡Las dimensiones volvieron a la normalidad!', 'The twisted dimensions returned to normal!'),
        ('¡Empezó a nevar!', 'It started to snow!'),
        ('Dejó de llover.', 'The rain stopped.'),
        ('¡La luz del sol se intensificó!', 'The sunlight turned harsh!'),
        ('¡El terreno se volvió extraño!', 'The battlefield got weird!'),
        ('¡Un viento afín sopla detrás de tu equipo!', 'Tailwind blew from behind your team!'),
        ('¡El viento afín del equipo rival cesó!', "The opposing team's Tailwind petered out!"),
        ('¡Pantalla de Luz de tu equipo desapareció!', "Your team's Light Screen wore off!"),
        ('¡Reflejo refuerza al equipo rival!', 'Reflect made the opposing team stronger!'),
        ('Habilidad de Incineroar enemigo\nIntimidación', "The opposing Incineroar's\nIntimidate"),
        ('Objeto de Milotic\nRestos', "Milotic's\nLeftovers"),
        ('¡Ganaste!', 'You won the battle!'),
        ('¡El combate terminó!', 'The battle has ended!'),
        ('¡Alice se rindió!', 'The battle has ended!'),
        ('¡Es superefectivo!', "It's super effective!"),
        ('¡Un golpe crítico!', 'A critical hit!'),
    ],
    'ko': [
        ('상대 한카리아스의 지진!', 'The opposing Garchomp used Earthquake!'),
        ('밀로틱은 방어를 썼다!', 'Milotic used Protect!'),
        ('상대 리자몽은 메가리자몽 X로 메가진화했다!', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('Alice는 한카리아스와 에써르를 내보냈다!', 'Trainer sent out Garchomp and Indeedee!'),
        ('가랏! 밀로틱!', 'Go! Milotic!'),
        ('밀로틱! 돌아와!', 'Milotic, come back!'),
        ('Alice는 한카리아스를 볼로 되돌렸다!', 'Trainer withdrew Garchomp!'),
        ('상대 에써르는 쓰러졌다!', 'The opposing Indeedee fainted!'),
        ('상대 어흥염의 공격이 크게 떨어졌다!', "The opposing Incineroar's Attack fell harshly!"),
        ('한카리아스의 스피드가 올랐다!', "Garchomp's Speed rose!"),
        ('밀로틱은 독에 걸렸다!', 'Milotic was poisoned!'),
        ('밀로틱은 맹독에 걸렸다!', 'Milotic was badly poisoned!'),
        ('밀로틱은 화상을 입었다!', 'Milotic was burned!'),
        ('밀로틱은 마비되었다!', 'Milotic was paralyzed!'),
        ('밀로틱은 잠들어 버렸다!', 'Milotic fell asleep!'),
        ('밀로틱은 잠에서 깼다!', 'Milotic woke up!'),
        ('밀로틱은 얼어붙었다!', 'Milotic was frozen solid!'),
        ('밀로틱의 얼음이 녹았다!', 'Milotic thawed out!'),
        ('밀로틱은 혼란에 빠졌다!', 'Milotic became confused!'),
        ('밀로틱의 혼란이 풀렸다!', 'Milotic snapped out of its confusion!'),
        ('밀로틱은 독의 데미지를 받고 있다!', 'Milotic is hurt by its poisoning!'),
        ('밀로틱은 화상의 데미지를 받고 있다!', 'Milotic is hurt by its burn!'),
        ('상대 한카리아스는 몸을 지켰다!', 'The opposing Garchomp protected itself!'),
        ('에써르는 공간을 뒤틀었다!', 'Indeedee twisted the dimensions!'),
        ('뒤틀린 공간이 원래대로 돌아왔다!', 'The twisted dimensions returned to normal!'),
        ('눈이 내리기 시작했다!', 'It started to snow!'),
        ('비가 그쳤다.', 'The rain stopped.'),
        ('햇살이 강해졌다!', 'The sunlight turned harsh!'),
        ('발밑이 이상해졌다!', 'The battlefield got weird!'),
        ('우리 편에 순풍이 불기 시작했다!', 'Tailwind blew from behind your team!'),
        ('상대 편의 순풍이 멎었다!', "The opposing team's Tailwind petered out!"),
        ('우리 편의 빛의장막이 사라졌다!', "Your team's Light Screen wore off!"),
        ('상대 편은 리플렉터로 강해졌다!', 'Reflect made the opposing team stronger!'),
        ('상대 어흥염의\n위협', "The opposing Incineroar's\nIntimidate"),
        ('밀로틱의\n먹다남은음식', "Milotic's\nLeftovers"),
        ('승부에서 이겼다!', 'You won the battle!'),
        ('배틀이 종료되었습니다!', 'The battle has ended!'),
        ('Alice는 항복했다!', 'The battle has ended!'),
        ('효과가 굉장했다!', "It's super effective!"),
        ('급소에 맞았다!', 'A critical hit!'),
    ],
    'es': [
        ('¡Garchomp enemigo ha usado Terremoto!', 'The opposing Garchomp used Earthquake!'),
        ('¡Milotic ha usado Protección!', 'Milotic used Protect!'),
        ('¡Charizard enemigo ha megaevolucionado en Mega-Charizard X!', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('¡Alice ha enviado a Garchomp y Indeedee!', 'Trainer sent out Garchomp and Indeedee!'),
        ('¡Adelante, Milotic!', 'Go! Milotic!'),
        ('¡Milotic, vuelve!', 'Milotic, come back!'),
        ('¡Alice ha retirado a Garchomp!', 'Trainer withdrew Garchomp!'),
        ('¡Indeedee enemigo se ha debilitado!', 'The opposing Indeedee fainted!'),
        ('¡El Ataque de Incineroar enemigo ha bajado mucho!', "The opposing Incineroar's Attack fell harshly!"),
        ('¡La Velocidad de Garchomp ha subido!', "Garchomp's Speed rose!"),
        ('¡Milotic ha sido envenenado!', 'Milotic was poisoned!'),
        ('¡Milotic ha sido gravemente envenenado!', 'Milotic was badly poisoned!'),
        ('¡Milotic ha sido quemado!', 'Milotic was burned!'),
        ('¡Milotic está paralizado!', 'Milotic was paralyzed!'),
        ('¡Milotic se ha dormido!', 'Milotic fell asleep!'),
        ('¡Milotic se ha despertado!', 'Milotic woke up!'),
        ('¡Milotic ha sido congelado!', 'Milotic was frozen solid!'),
        ('¡Milotic ya no está congelado!', 'Milotic thawed out!'),
        ('¡Milotic está confuso!', 'Milotic became confused!'),
        ('¡Milotic ya no está confuso!', 'Milotic snapped out of its confusion!'),
        ('¡Milotic sufre por el veneno!', 'Milotic is hurt by its poisoning!'),
        ('¡Milotic sufre por las quemaduras!', 'Milotic is hurt by its burn!'),
        ('¡Garchomp enemigo se ha protegido!', 'The opposing Garchomp protected itself!'),
        ('¡Indeedee ha alterado las dimensiones!', 'Indeedee twisted the dimensions!'),
        ('¡Las dimensiones han vuelto a la normalidad!', 'The twisted dimensions returned to normal!'),
        ('¡Ha empezado a nevar!', 'It started to snow!'),
        ('Ha dejado de llover.', 'The rain stopped.'),
        ('¡La luz del sol se ha intensificado!', 'The sunlight turned harsh!'),
        ('¡El terreno se ha vuelto extraño!', 'The battlefield got weird!'),
        ('¡Un viento afín sopla detrás de tu equipo!', 'Tailwind blew from behind your team!'),
        ('¡El viento afín del equipo rival ha cesado!', "The opposing team's Tailwind petered out!"),
        ('¡Pantalla de Luz de tu equipo ha desaparecido!', "Your team's Light Screen wore off!"),
        ('¡Reflejo refuerza al equipo rival!', 'Reflect made the opposing team stronger!'),
        ('Habilidad de Incineroar enemigo\nIntimidación', "The opposing Incineroar's\nIntimidate"),
        ('Objeto de Milotic\nRestos', "Milotic's\nLeftovers"),
        ('¡Has ganado!', 'You won the battle!'),
        ('¡El combate ha terminado!', 'The battle has ended!'),
        ('¡Alice se ha rendido!', 'The battle has ended!'),
        ('¡Es supereficaz!', "It's super effective!"),
        ('¡Un golpe crítico!', 'A critical hit!'),
    ],
    'it': [
        ('Garchomp avversario usa Terremoto!', 'The opposing Garchomp used Earthquake!'),
        ('Milotic usa Protezione!', 'Milotic used Protect!'),
        ('Charizard avversario si è megaevoluto in MegaCharizard X!', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('Alice manda in campo Garchomp e Indeedee!', 'Trainer sent out Garchomp and Indeedee!'),
        ('Vai, Milotic!', 'Go! Milotic!'),
        ('Milotic, torna!', 'Milotic, come back!'),
        ('Alice ritira Garchomp!', 'Trainer withdrew Garchomp!'),
        ('Indeedee avversario è esausto!', 'The opposing Indeedee fainted!'),
        ("L'Attacco di Incineroar avversario diminuisce di molto!", "The opposing Incineroar's Attack fell harshly!"),
        ('La Velocità di Garchomp aumenta!', "Garchomp's Speed rose!"),
        ('Milotic è stato avvelenato!', 'Milotic was poisoned!'),
        ('Milotic è stato iperavvelenato!', 'Milotic was badly poisoned!'),
        ('Milotic è stato scottato!', 'Milotic was burned!'),
        ('Milotic è paralizzato!', 'Milotic was paralyzed!'),
        ('Milotic si addormenta!', 'Milotic fell asleep!'),
        ('Milotic si sveglia!', 'Milotic woke up!'),
        ('Milotic è stato congelato!', 'Milotic was frozen solid!'),
        ('Milotic non è più congelato!', 'Milotic thawed out!'),
        ('Milotic è confuso!', 'Milotic became confused!'),
        ('Milotic non è più confuso!', 'Milotic snapped out of its confusion!'),
        ('Milotic soffre per il veleno!', 'Milotic is hurt by its poisoning!'),
        ('Milotic soffre per la scottatura!', 'Milotic is hurt by its burn!'),
        ('Garchomp avversario si protegge!', 'The opposing Garchomp protected itself!'),
        ('Indeedee distorce le dimensioni!', 'Indeedee twisted the dimensions!'),
        ('Le dimensioni distorte tornano normali!', 'The twisted dimensions returned to normal!'),
        ('Inizia a nevicare!', 'It started to snow!'),
        ('Smette di piovere.', 'The rain stopped.'),
        ('La luce del sole si intensifica!', 'The sunlight turned harsh!'),
        ('Il campo di lotta diventa bizzarro!', 'The battlefield got weird!'),
        ('Un vento favorevole soffia dietro la tua squadra!', 'Tailwind blew from behind your team!'),
        ('Il vento favorevole della squadra avversaria si placa!', "The opposing team's Tailwind petered out!"),
        ('Lo Schermoluce della tua squadra svanisce!', "Your team's Light Screen wore off!"),
        ('Riflesso rafforza la squadra avversaria!', 'Reflect made the opposing team stronger!'),
        ('Abilità di Incineroar avversario\nPrepotenza', "The opposing Incineroar's\nIntimidate"),
        ('Strumento di Milotic\nAvanzi', "Milotic's\nLeftovers"),
        ('Hai vinto!', 'You won the battle!'),
        ('La lotta è finita!', 'The battle has ended!'),
        ('Alice si arrende!', 'The battle has ended!'),
        ('È superefficace!', "It's super effective!"),
        ('Brutto colpo!', 'A critical hit!'),
    ],
    'de': [
        ('Gegnerisches Knakrack setzt Erdbeben ein!', 'The opposing Garchomp used Earthquake!'),
        ('Milotic setzt Schutzschild ein!', 'Milotic used Protect!'),
        ('Gegnerisches Glurak führt eine Mega-Entwicklung zu Mega-Glurak X durch!', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('Alice schickt Knakrack und Servol in den Kampf!', 'Trainer sent out Garchomp and Indeedee!'),
        ('Los, Milotic!', 'Go! Milotic!'),
        ('Milotic, komm zurück!', 'Milotic, come back!'),
        ('Alice ruft Knakrack zurück!', 'Trainer withdrew Garchomp!'),
        ('Gegnerisches Servol wurde besiegt!', 'The opposing Indeedee fainted!'),
        ('Der Angriff von gegnerischem Fuegro sinkt stark!', "The opposing Incineroar's Attack fell harshly!"),
        ('Die Initiative von Knakrack steigt!', "Garchomp's Speed rose!"),
        ('Milotic wurde vergiftet!', 'Milotic was poisoned!'),
        ('Milotic wurde schwer vergiftet!', 'Milotic was badly poisoned!'),
        ('Milotic erleidet Verbrennungen!', 'Milotic was burned!'),
        ('Milotic wurde paralysiert!', 'Milotic was paralyzed!'),
        ('Milotic schläft ein!', 'Milotic fell asleep!'),
        ('Milotic wacht auf!', 'Milotic woke up!'),
        ('Milotic wurde eingefroren!', 'Milotic was frozen solid!'),
        ('Milotic taut auf!', 'Milotic thawed out!'),
        ('Milotic wurde verwirrt!', 'Milotic became confused!'),
        ('Milotic ist nicht mehr verwirrt!', 'Milotic snapped out of its confusion!'),
        ('Milotic leidet unter der Vergiftung!', 'Milotic is hurt by its poisoning!'),
        ('Milotic leidet unter den Verbrennungen!', 'Milotic is hurt by its burn!'),
        ('Gegnerisches Knakrack schützt sich!', 'The opposing Garchomp protected itself!'),
        ('Servol verdreht die Dimensionen!', 'Indeedee twisted the dimensions!'),
        ('Die verdrehten Dimensionen sind wieder normal!', 'The twisted dimensions returned to normal!'),
        ('Es fängt an zu schneien!', 'It started to snow!'),
        ('Es hört auf zu regnen.', 'The rain stopped.'),
        ('Die Sonne scheint sehr stark!', 'The sunlight turned harsh!'),
        ('Das Kampffeld wird seltsam!', 'The battlefield got weird!'),
        ('Rückenwind weht hinter deinem Team!', 'Tailwind blew from behind your team!'),
        ('Der Rückenwind des gegnerischen Teams lässt nach!', "The opposing team's Tailwind petered out!"),
        ('Der Lichtschild deines Teams lässt nach!', "Your team's Light Screen wore off!"),
        ('Reflektor stärkt das gegnerische Team!', 'Reflect made the opposing team stronger!'),
        ('Gegnerisches Fuegros\nBedroher', "The opposing Incineroar's\nIntimidate"),
        ('Milotics\nÜberreste', "Milotic's\nLeftovers"),
        ('Du hast gewonnen!', 'You won the battle!'),
        ('Der Kampf ist vorbei!', 'The battle has ended!'),
        ('Alice gibt auf!', 'The battle has ended!'),
        ('Das ist sehr effektiv!', "It's super effective!"),
        ('Ein Volltreffer!', 'A critical hit!'),
    ],
    'fr': [
        ('Carchacrok adverse utilise Séisme !', 'The opposing Garchomp used Earthquake!'),
        ('Milobellus utilise Abri !', 'Milotic used Protect!'),
        ('Dracaufeu adverse méga-évolue en Méga-Dracaufeu X !', 'The opposing Charizard Mega Evolved into Mega Charizard X!'),
        ('Alice envoie Carchacrok et Wimessir !', 'Trainer sent out Garchomp and Indeedee!'),
        ('Milobellus, à toi de jouer !', 'Go! Milotic!'),
        ('Milobellus, reviens !', 'Milotic, come back!'),
        ('Alice rappelle Carchacrok !', 'Trainer withdrew Garchomp!'),
        ('Wimessir adverse est K.O. !', 'The opposing Indeedee fainted!'),
        ("L'Attaque de Félinferno adverse baisse beaucoup !", "The opposing Incineroar's Attack fell harshly!"),
        ('La Vitesse de Carchacrok augmente !', "Garchomp's Speed rose!"),
        ('Milobellus est empoisonné !', 'Milotic was poisoned!'),
        ('Milobellus est gravement empoisonné !', 'Milotic was badly poisoned!'),
        ('Milobellus est brûlé !', 'Milotic was burned!'),
        ('Milobellus est paralysé !', 'Milotic was paralyzed!'),
        ("Milobellus s'endort !", 'Milotic fell asleep!'),
        ('Milobellus se réveille !', 'Milotic woke up!'),
        ('Milobellus est gelé !', 'Milotic was frozen solid!'),
        ("Milobellus n'est plus gelé !", 'Milotic thawed out!'),
        ('Milobellus devient confus !', 'Milotic became confused!'),
        ("Milobellus n'est plus confus !", 'Milotic snapped out of its confusion!'),
        ('Milobellus souffre du poison !', 'Milotic is hurt by its poisoning!'),
        ('Milobellus souffre de sa brûlure !', 'Milotic is hurt by its burn!'),
        ('Carchacrok adverse se protège !', 'The opposing Garchomp protected itself!'),
        ('Wimessir tord les dimensions !', 'Indeedee twisted the dimensions!'),
        ('Les dimensions redeviennent normales !', 'The twisted dimensions returned to normal!'),
        ('Il se met à neiger !', 'It started to snow!'),
        ("La pluie s'arrête.", 'The rain stopped.'),
        ('Le soleil brille intensément !', 'The sunlight turned harsh!'),
        ('Le terrain devient étrange !', 'The battlefield got weird!'),
        ('Un vent arrière souffle derrière votre équipe !', 'Tailwind blew from behind your team!'),
        ("Le vent arrière de l'équipe adverse cesse de souffler !", "The opposing team's Tailwind petered out!"),
        ('Le Mur Lumière de votre équipe se dissipe !', "Your team's Light Screen wore off!"),
        ("Protection renforce l'équipe adverse !", 'Reflect made the opposing team stronger!'),
        ('Talent de Félinferno adverse\nIntimidation', "The opposing Incineroar's\nIntimidate"),
        ('Objet de Milobellus\nRestes', "Milotic's\nLeftovers"),
        ('Vous avez gagné !', 'You won the battle!'),
        ('Le combat est terminé !', 'The battle has ended!'),
        ('Alice abandonne le combat !', 'The battle has ended!'),
        ("C'est super efficace !", "It's super effective!"),
        ('Coup critique !', 'A critical hit!'),
    ],
}


@pytest.mark.parametrize('language,text,english', [
    (language, text, english) for language in NEW_LANGUAGES for text, english in CASES[language]])
def test_localized_events_match_english_semantics(language, text, english):
    expected = parse_direct_log_event(english)
    assert expected is not None, english
    assert parse_direct_log_event(text, language=language) == expected


@pytest.mark.parametrize('language,text,english', [
    ('fr', 'Le Carchacrok adverse utilise Séisme !', 'The opposing Garchomp used Earthquake!'),
    ('fr', "L'Attaque de Carchacrok augmente énormément !", "Garchomp's Attack rose drastically!"),
    ('de', 'Knakrack (Gegner) setzt Erdbeben ein!', 'The opposing Garchomp used Earthquake!'),
    ('de', 'Die Verteidigung von Knakrack sinkt drastisch!', "Garchomp's Defense fell severely!"),
    ('it', 'Il Garchomp avversario usa Terremoto!', 'The opposing Garchomp used Earthquake!'),
    ('it', "L'Attacco Speciale di Milotic aumenta di molto!", "Milotic's Sp. Atk rose sharply!"),
    ('es', '¡El Garchomp enemigo ha usado Terremoto!', 'The opposing Garchomp used Earthquake!'),
    ('es', '¡La Defensa Especial de Milotic ha bajado muchísimo!', "Milotic's Sp. Def fell severely!"),
    ('ko', '상대 한카리아스는 지진을 썼다!', 'The opposing Garchomp used Earthquake!'),
    ('ko', '상대\n한카리아스의\n지진!', 'The opposing Garchomp used Earthquake!'),
    ('ko', '밀로틱의 특수방어가 대폭 올랐다!', "Milotic's Sp. Def rose drastically!"),
    ('es-419', '¡El Pikachu enemigo usó Atactrueno!', 'The opposing Pikachu used Thunderbolt!'),
    ('es-419', '¡La Velocidad de Garchomp subió muchísimo!', "Garchomp's Speed rose drastically!"),
])
def test_articles_wrapping_and_larger_stat_changes(language, text, english):
    assert parse_direct_log_event(text, language=language) == parse_direct_log_event(english)


def test_spanish_regions_use_independent_exact_move_names(qapp):
    from src.battle_helper.ui.localization import install_localization, tr
    for language, move, other in [('es', 'Rayo', 'Atactrueno'), ('es-419', 'Atactrueno', 'Rayo')]:
        text = f'¡Pikachu enemigo usó {move}!'
        assert parse_direct_log_event(text, language=language) == parse_direct_log_event('The opposing Pikachu used Thunderbolt!')
        assert parse_direct_log_event(f'¡Pikachu enemigo usó {other}!', language=language) is None
        install_localization(qapp, language)
        assert tr('Thunderbolt') == move
    install_localization(qapp, 'en')


@pytest.mark.parametrize('language', NEW_LANGUAGES)
def test_names_catalog_ui_placeholders_and_unknown_text(language):
    from src.battle_helper.ui.localization import catalog
    names = name_catalog(language)
    assert names['revision'] == name_catalog('ja')['revision']
    assert names['sha256'] == name_catalog('ja')['sha256']
    assert len(names['species']) == 1025 and len(names['moves']) >= 900
    assert len(names['abilities']) == 310 and len(names['items']) >= 1500
    ui = catalog(language)
    assert set(ui) == set(catalog('ja'))
    fields = lambda s: sorted(f for _, f, _, _ in Formatter().parse(s) if f is not None)
    assert all(fields(key) == fields(value) for key, value in ui.items())
    # Nicknames, unrecognized attacks, confirmation prompts and three send-outs
    # must never invent a battle action or an identity.
    move = CASES[language][0][0]
    species = names['species']['Garchomp']
    for text in (move.replace(species, 'UnknownNick'), move.replace(names['moves']['Earthquake'], 'UnknownMove'),
                 CASES[language][-5][0] + '?', 'UnknownNick', 'Unknown announcement'):
        assert canonical_game_text(text, language) == text
        assert parse_direct_log_event(text, language=language) is None
    raw = {'sequence': 6, 'native_id': 1234, 'form': 1, 'name': species,
           'moves': [{'move_name': names['moves']['Thunderbolt'], 'pp': 10}],
           'ability_text': names['abilities']['Intimidate'], 'raw_hex': species}
    original = deepcopy(raw)
    result = canonical_game_row(raw, language)
    assert raw == original and result['native_id'] == 1234 and result['form'] == 1
    assert result['name'] == 'Garchomp' and result['moves'][0]['move_name'] == 'Thunderbolt'
    assert result['ability_text'] == 'Intimidate' and result['raw_hex'] == species
    assert canonical_name(names['species']['Kingambit'], 'species', language) == 'Kingambit'


@pytest.mark.parametrize('language', NEW_LANGUAGES)
@pytest.mark.parametrize('profile_name', ['lean', 'standard'])
def test_language_menu_persists_ui_and_live_parser(qapp, tmp_path, monkeypatch, language, profile_name):
    import config.helper_paths as paths
    from src.battle_helper.localization import saved_language
    from src.battle_helper.runtime import LEAN_PROFILE, STANDARD_PROFILE
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.localization import catalog
    monkeypatch.setattr(paths, 'user_root', lambda: tmp_path)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE if profile_name == 'lean' else STANDARD_PROFILE)
    window.desktop_services = services
    action = next(a for a in services.language_group.actions() if a.data() == language)
    action.trigger()
    assert action.isChecked() and controller.language == saved_language() == language
    assert window._tabs_widget.tabText(0) == catalog(language)['Damage']
    assert window._tabs_widget.tabText(1) == catalog(language)['Threats']
    assert action.text() == LANGUAGES[language]
    services.change_language('en')
    assert window._tabs_widget.tabText(0) == 'Damage'
    window.close()


@pytest.mark.parametrize('language', NEW_LANGUAGES)
def test_replay_language_change_preserves_recording_and_detects_slots(qapp, tmp_path, language):
    from test_battle_helper_direct_ingress import _journal
    from src.battle_helper.ui.controller import HelperController
    events = _journal(tmp_path, source_time_ns=10**9)
    with events.open('a', encoding='utf8') as stream:
        for sequence, text in enumerate((CASES[language][3][0], CASES[language][0][0], CASES[language][-4][0]), 4):
            stream.write(json.dumps({'sequence': sequence, 'host_monotonic_ns': 10**9 + sequence,
                                    'kind': 'ui_text_candidate', 'payload': {'phase': 'changed', 'text': text}}, ensure_ascii=False) + '\n')
    original = events.read_bytes()
    controller = HelperController(start_worker=False)
    controller.open_direct_journal(events)
    generation = controller.gate.source_generation
    controller.set_language(language)
    assert controller.gate.source_generation > generation
    assert any(packet.get('text_opponent_slots', {}).get('A', {}).get('species') == 'garchomp'
               and packet.get('text_opponent_slots', {}).get('B', {}).get('species') == 'indeedee'
               for packet in controller.source._packets)
    assert any(name_catalog(language)['moves']['Earthquake'] in mark.label for mark in controller.source.bookmarks)
    assert events.read_bytes() == original
    controller.close()


@pytest.mark.parametrize('language', NEW_LANGUAGES)
def test_localized_export_redacts_trainers_and_keeps_canonical_events(tmp_path, language):
    from test_battle_helper_hosted import session
    from src.battle_helper.log_sharing import export_session
    directory = session(tmp_path / 'session')
    path = directory / 'events.jsonl'
    texts = [CASES[language][3][0].replace('Alice', 'Alice B.'), CASES[language][0][0],
             CASES[language][-3][0].replace('Alice', 'Alice B.'), CASES[language][6][0].replace('Alice', 'Alice B.')]
    with path.open('w', encoding='utf8') as stream:
        for sequence, text in enumerate(texts):
            stream.write(json.dumps({'kind': 'ui_text_candidate', 'sequence': sequence,
                                    'payload': {'phase': 'changed', 'text': text}}, ensure_ascii=False) + '\n')
        stream.write(json.dumps({'kind': 'finished', 'payload': {}}) + '\n')
    original = path.read_bytes()
    payload = export_session(directory)
    result = json.loads(gzip.decompress(payload))
    serialized = json.dumps(result, ensure_ascii=False)
    assert 'Alice' not in serialized and '[player]' in serialized
    assert 'Garchomp' in serialized and 'earthquake' in serialized
    assert name_catalog(language)['moves']['Earthquake'] in serialized
    assert path.read_bytes() == original


@pytest.mark.parametrize('language', NEW_LANGUAGES)
def test_bad_senders_forms_popups_and_results_do_not_invent_state(language):
    names = name_catalog(language)
    sender = CASES[language][3][0]
    # A list with a third species cannot be squeezed into the two active slots.
    third = sender.replace(names['species']['Indeedee'],
                           names['species']['Indeedee'] + ', ' + names['species']['Milotic'])
    mega = CASES[language][2][0]
    explicit_form = {'fr': 'Méga-Dracaufeu X', 'de': 'Mega-Glurak X', 'it': 'MegaCharizard X',
                     'es': 'Mega-Charizard X', 'es-419': 'Mega-Charizard X', 'ko': '메가리자몽 X'}[language]
    base_only = mega.replace(explicit_form, names['species']['Charizard'])
    for text in (third, base_only, CASES[language][-4][0] + '?', CASES[language][-3][0] + '?',
                 CASES[language][33][0].replace(names['abilities']['Intimidate'], 'UnknownAbility')):
        assert canonical_game_text(text, language) == text
        assert parse_direct_log_event(text, language=language) is None
