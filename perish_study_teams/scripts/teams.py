# Team definitions for the Perish Trap study.
# Each Pokemon: species, item, ability, tera (masked in battle, required by the format), EVs, nature, moves.

def P(sp, it, ab, te, ev, na, mv):
    return dict(sp=sp, it=it, ab=ab, te=te, ev=ev, na=na, mv=mv)

# Our team, in fixed order. Slots 1-2 lead (Gothitelle + Gengar), slots 3-4 are the back.
OURS = {"ours_perish_trap": [
    P("Gothitelle", "Sitrus Berry", "Shadow Tag", "Water", "252 HP / 132 Def / 124 SpD", "Bold",
      ["Psychic", "Protect", "Helping Hand", "Trick Room"]),
    P("Gengar", "Focus Sash", "Cursed Body", "Dark", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Perish Song", "Protect", "Shadow Ball", "Sludge Bomb"]),
    P("Incineroar", "Safety Goggles", "Intimidate", "Grass", "252 HP / 4 Atk / 132 Def / 116 SpD / 4 Spe", "Careful",
      ["Fake Out", "Parting Shot", "Knock Off", "Flare Blitz"]),
    P("Amoonguss", "Rocky Helmet", "Regenerator", "Water", "236 HP / 156 Def / 116 SpD", "Relaxed",
      ["Spore", "Rage Powder", "Pollen Puff", "Protect"]),
]}

# Env A: Perish Trap favoured. No Ghost types, no pivot or forced-switch moves, no Sucker Punch,
# no Taunt/Encore/Imprison, no Soundproof, no escape items (Shed Shell, Eject Button/Pack, Red Card).
ENV_A = {
"A01_trick_room_sun": [
    P("Hatterene", "Life Orb", "Magic Bounce", "Fairy", "252 HP / 252 SpA / 4 SpD", "Quiet",
      ["Trick Room", "Dazzling Gleam", "Psychic", "Protect"]),
    P("Torkoal", "Charcoal", "Drought", "Fire", "252 HP / 252 SpA / 4 SpD", "Quiet",
      ["Eruption", "Heat Wave", "Earth Power", "Protect"]),
    P("Ursaluna", "Flame Orb", "Guts", "Normal", "252 HP / 252 Atk / 4 SpD", "Brave",
      ["Facade", "Headlong Rush", "Swords Dance", "Protect"]),
    P("Amoonguss", "Sitrus Berry", "Regenerator", "Water", "252 HP / 156 Def / 100 SpD", "Relaxed",
      ["Spore", "Rage Powder", "Pollen Puff", "Protect"]),
],
"A02_rain_bulky": [
    P("Pelipper", "Damp Rock", "Drizzle", "Flying", "252 HP / 252 SpA / 4 SpD", "Modest",
      ["Hurricane", "Weather Ball", "Wide Guard", "Protect"]),
    P("Archaludon", "Assault Vest", "Stamina", "Electric", "252 HP / 252 SpA / 4 SpD", "Modest",
      ["Electro Shot", "Draco Meteor", "Flash Cannon", "Body Press"]),
    P("Barraskewda", "Life Orb", "Swift Swim", "Water", "4 HP / 252 Atk / 252 Spe", "Adamant",
      ["Liquidation", "Close Combat", "Aqua Jet", "Protect"]),
    P("Garganacl", "Leftovers", "Purifying Salt", "Water", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Salt Cure", "Recover", "Wide Guard", "Protect"]),
],
"A03_sun_offense": [
    P("Ninetales", "Heat Rock", "Drought", "Fire", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Heat Wave", "Solar Beam", "Will-O-Wisp", "Protect"]),
    P("Venusaur", "Life Orb", "Chlorophyll", "Grass", "4 HP / 252 SpA / 252 Spe", "Modest",
      ["Giga Drain", "Sludge Bomb", "Earth Power", "Protect"]),
    P("Arcanine", "Sitrus Berry", "Intimidate", "Normal", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Flare Blitz", "Extreme Speed", "Will-O-Wisp", "Protect"]),
    P("Lilligant-Hisui", "Choice Scarf", "Chlorophyll", "Fighting", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Close Combat", "Leaf Blade", "Ice Spinner", "Petal Blizzard"]),
],
"A04_commander": [
    P("Dondozo", "Leftovers", "Unaware", "Water", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Wave Crash", "Order Up", "Earthquake", "Protect"]),
    P("Tatsugiri", "Choice Scarf", "Commander", "Dragon", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Draco Meteor", "Muddy Water", "Icy Wind", "Dragon Pulse"]),
    P("Clefairy", "Eviolite", "Friend Guard", "Fairy", "252 HP / 252 Def / 4 SpD", "Bold",
      ["Follow Me", "Helping Hand", "Moonblast", "Protect"]),
    P("Garchomp", "Clear Amulet", "Rough Skin", "Ground", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"]),
],
"A05_trick_room_bulk": [
    P("Porygon2", "Eviolite", "Download", "Normal", "252 HP / 4 Def / 252 SpD", "Calm",
      ["Trick Room", "Tri Attack", "Recover", "Ice Beam"]),
    P("Farigiraf", "Safety Goggles", "Armor Tail", "Normal", "252 HP / 252 SpA / 4 SpD", "Quiet",
      ["Trick Room", "Psychic", "Hyper Voice", "Protect"]),
    P("Crabominable", "Sitrus Berry", "Iron Fist", "Fighting", "252 HP / 252 Atk / 4 SpD", "Brave",
      ["Drain Punch", "Ice Hammer", "Close Combat", "Protect"]),
    P("Gastrodon", "Leftovers", "Storm Drain", "Water", "252 HP / 4 Def / 252 SpD", "Calm",
      ["Earth Power", "Muddy Water", "Recover", "Protect"]),
],
"A06_dragon_offense": [
    P("Dragonite", "Choice Band", "Inner Focus", "Normal", "4 HP / 252 Atk / 252 Spe", "Adamant",
      ["Extreme Speed", "Dragon Claw", "Fire Punch", "Iron Head"]),
    P("Volcarona", "Leftovers", "Flame Body", "Fire", "252 HP / 4 SpA / 252 Spe", "Timid",
      ["Quiver Dance", "Fiery Dance", "Bug Buzz", "Protect"]),
    P("Baxcalibur", "Loaded Dice", "Thermal Exchange", "Dragon", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Icicle Spear", "Glaive Rush", "Ice Shard", "Protect"]),
    P("Maushold", "Rocky Helmet", "Friend Guard", "Normal", "252 HP / 4 Atk / 252 Spe", "Jolly",
      ["Follow Me", "Super Fang", "Feint", "Protect"]),
],
"A07_sand": [
    P("Tyranitar", "Assault Vest", "Sand Stream", "Rock", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Rock Slide", "Knock Off", "Low Kick", "Ice Punch"]),
    P("Excadrill", "Life Orb", "Sand Rush", "Ground", "4 HP / 252 Atk / 252 Spe", "Adamant",
      ["High Horsepower", "Iron Head", "Rock Slide", "Protect"]),
    P("Glimmora", "Focus Sash", "Toxic Debris", "Rock", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Power Gem", "Sludge Bomb", "Earth Power", "Protect"]),
    P("Clefable", "Sitrus Berry", "Magic Guard", "Fairy", "252 HP / 252 Def / 4 SpD", "Bold",
      ["Follow Me", "Moonblast", "Helping Hand", "Protect"]),
],
"A08_balance_intimidate": [
    P("Gyarados", "Sitrus Berry", "Intimidate", "Water", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Waterfall", "Thunder Wave", "Dragon Dance", "Protect"]),
    P("Hydreigon", "Choice Specs", "Levitate", "Dark", "4 HP / 252 SpA / 252 Spe", "Modest",
      ["Draco Meteor", "Dark Pulse", "Flamethrower", "Earth Power"]),
    P("Tinkaton", "Air Balloon", "Mold Breaker", "Fairy", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Gigaton Hammer", "Play Rough", "Fake Out", "Protect"]),
    P("Indeedee-F", "Psychic Seed", "Psychic Surge", "Psychic", "252 HP / 252 Def / 4 SpD", "Bold",
      ["Follow Me", "Trick Room", "Psychic", "Protect"]),
],
"A09_screens_grass": [
    P("Ursaluna-Bloodmoon", "Assault Vest", "Mind's Eye", "Normal", "252 HP / 252 SpA / 4 SpD", "Modest",
      ["Blood Moon", "Hyper Voice", "Earth Power", "Vacuum Wave"]),
    P("Grimmsnarl", "Light Clay", "Prankster", "Dark", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Reflect", "Light Screen", "Spirit Break", "Thunder Wave"]),
    P("Kingambit", "Black Glasses", "Defiant", "Dark", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Kowtow Cleave", "Iron Head", "Swords Dance", "Protect"]),
    P("Rillaboom", "Miracle Seed", "Grassy Surge", "Grass", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Grassy Glide", "Wood Hammer", "Fake Out", "Protect"]),
],
"A10_psychic": [
    P("Armarouge", "Life Orb", "Flash Fire", "Fire", "252 HP / 252 SpA / 4 SpD", "Quiet",
      ["Armor Cannon", "Expanding Force", "Trick Room", "Protect"]),
    P("Espathra", "Leftovers", "Speed Boost", "Psychic", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Lumina Crash", "Dazzling Gleam", "Calm Mind", "Protect"]),
    P("Gallade", "Clear Amulet", "Sharpness", "Fighting", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Sacred Sword", "Psycho Cut", "Leaf Blade", "Protect"]),
    P("Gardevoir", "Pixie Plate", "Trace", "Fairy", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Moonblast", "Psyshock", "Dazzling Gleam", "Protect"]),
],
}

# Env B: Perish Trap countered. Each team has at least two counters: Ghost types (immune to Shadow Tag),
# pivot moves, Sucker Punch, Taunt/Encore, Soundproof.
ENV_B = {
"B01_ghost_pivot_core": [
    P("Gholdengo", "Life Orb", "Good as Gold", "Steel", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"]),
    P("Incineroar", "Safety Goggles", "Intimidate", "Grass", "252 HP / 4 Atk / 132 Def / 116 SpD / 4 Spe", "Careful",
      ["Fake Out", "Parting Shot", "Knock Off", "Flare Blitz"]),
    P("Rillaboom", "Assault Vest", "Grassy Surge", "Grass", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Grassy Glide", "Wood Hammer", "Fake Out", "U-turn"]),
    P("Kingambit", "Black Glasses", "Defiant", "Dark", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"]),
],
"B02_tailwind_ghost": [
    P("Dragapult", "Life Orb", "Clear Body", "Dragon", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Dragon Darts", "Phantom Force", "U-turn", "Protect"]),
    P("Whimsicott", "Focus Sash", "Prankster", "Fairy", "252 HP / 4 SpA / 252 Spe", "Timid",
      ["Tailwind", "Taunt", "Encore", "Moonblast"]),
    P("Meowscarada", "Choice Band", "Protean", "Grass", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Flower Trick", "Knock Off", "U-turn", "Sucker Punch"]),
    P("Talonflame", "Sharp Beak", "Gale Wings", "Flying", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Brave Bird", "Flare Blitz", "Tailwind", "Protect"]),
],
"B03_rain_ghost": [
    P("Pelipper", "Damp Rock", "Drizzle", "Flying", "252 HP / 252 SpA / 4 SpD", "Modest",
      ["Hurricane", "Weather Ball", "U-turn", "Protect"]),
    P("Basculegion", "Mystic Water", "Swift Swim", "Water", "4 HP / 252 Atk / 252 Spe", "Adamant",
      ["Wave Crash", "Last Respects", "Aqua Jet", "Protect"]),
    P("Annihilape", "Leftovers", "Defiant", "Fighting", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Rage Fist", "Drain Punch", "Bulk Up", "Protect"]),
    P("Rotom-Wash", "Sitrus Berry", "Levitate", "Water", "252 HP / 4 SpA / 252 SpD", "Calm",
      ["Volt Switch", "Hydro Pump", "Will-O-Wisp", "Protect"]),
],
"B04_sun_ghost": [
    P("Torkoal", "Charcoal", "Drought", "Fire", "252 HP / 252 SpA / 4 SpD", "Quiet",
      ["Eruption", "Heat Wave", "Earth Power", "Protect"]),
    P("Ceruledge", "Life Orb", "Flash Fire", "Fire", "4 HP / 252 Atk / 252 Spe", "Adamant",
      ["Bitter Blade", "Poltergeist", "Shadow Sneak", "Protect"]),
    P("Grimmsnarl", "Light Clay", "Prankster", "Dark", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Reflect", "Light Screen", "Spirit Break", "Taunt"]),
    P("Talonflame", "Sharp Beak", "Gale Wings", "Flying", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Brave Bird", "Flare Blitz", "U-turn", "Protect"]),
],
"B05_soundproof_trick_room": [
    P("Sinistcha", "Sitrus Berry", "Hospitality", "Grass", "252 HP / 252 Def / 4 SpD", "Bold",
      ["Matcha Gotcha", "Rage Powder", "Trick Room", "Protect"]),
    P("Kommo-o", "Throat Spray", "Soundproof", "Dragon", "4 HP / 252 SpA / 252 Spe", "Timid",
      ["Clanging Scales", "Flash Cannon", "Aura Sphere", "Protect"]),
    P("Ursaluna", "Flame Orb", "Guts", "Normal", "252 HP / 252 Atk / 4 SpD", "Brave",
      ["Facade", "Headlong Rush", "Swords Dance", "Protect"]),
    P("Meowscarada", "Choice Band", "Protean", "Grass", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Flower Trick", "Knock Off", "U-turn", "Sucker Punch"]),
],
"B06_mimikyu_tailwind": [
    P("Mimikyu", "Mental Herb", "Disguise", "Ghost", "252 HP / 252 Atk / 4 SpD", "Brave",
      ["Trick Room", "Play Rough", "Shadow Sneak", "Protect"]),
    P("Whimsicott", "Covert Cloak", "Prankster", "Fairy", "252 HP / 4 SpA / 252 Spe", "Timid",
      ["Tailwind", "Taunt", "Encore", "Moonblast"]),
    P("Lycanroc-Dusk", "Life Orb", "Tough Claws", "Rock", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Accelerock", "Rock Slide", "Close Combat", "Sucker Punch"]),
    P("Garchomp", "Clear Amulet", "Rough Skin", "Ground", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"]),
],
"B07_houndstone_dark": [
    P("Houndstone", "Leftovers", "Fluffy", "Ghost", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Last Respects", "Play Rough", "Body Press", "Protect"]),
    P("Kingambit", "Black Glasses", "Defiant", "Dark", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"]),
    P("Rillaboom", "Assault Vest", "Grassy Surge", "Grass", "252 HP / 252 Atk / 4 SpD", "Adamant",
      ["Grassy Glide", "Wood Hammer", "Fake Out", "U-turn"]),
    P("Gyarados", "Sitrus Berry", "Intimidate", "Water", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Waterfall", "Taunt", "Thunder Wave", "Protect"]),
],
"B08_polteageist_pivot": [
    P("Polteageist", "White Herb", "Cursed Body", "Ghost", "4 HP / 252 SpA / 252 Spe", "Modest",
      ["Shell Smash", "Shadow Ball", "Giga Drain", "Protect"]),
    P("Incineroar", "Safety Goggles", "Intimidate", "Grass", "252 HP / 4 Atk / 132 Def / 116 SpD / 4 Spe", "Careful",
      ["Fake Out", "Parting Shot", "Knock Off", "Flare Blitz"]),
    P("Rotom-Heat", "Sitrus Berry", "Levitate", "Fire", "252 HP / 4 SpA / 252 SpD", "Calm",
      ["Volt Switch", "Overheat", "Will-O-Wisp", "Protect"]),
    P("Garchomp", "Clear Amulet", "Rough Skin", "Ground", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"]),
],
"B09_annihilape_pivot": [
    P("Annihilape", "Leftovers", "Defiant", "Fighting", "252 HP / 4 Atk / 252 SpD", "Careful",
      ["Rage Fist", "Drain Punch", "Bulk Up", "Protect"]),
    P("Meowscarada", "Choice Band", "Protean", "Grass", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Flower Trick", "Knock Off", "U-turn", "Sucker Punch"]),
    P("Rotom-Wash", "Sitrus Berry", "Levitate", "Water", "252 HP / 4 SpA / 252 SpD", "Calm",
      ["Volt Switch", "Hydro Pump", "Will-O-Wisp", "Protect"]),
    P("Amoonguss", "Rocky Helmet", "Regenerator", "Water", "236 HP / 156 Def / 116 SpD", "Relaxed",
      ["Spore", "Rage Powder", "Pollen Puff", "Protect"]),
],
"B10_double_ghost_offense": [
    P("Gholdengo", "Choice Specs", "Good as Gold", "Steel", "4 HP / 252 SpA / 252 Spe", "Modest",
      ["Make It Rain", "Shadow Ball", "Dazzling Gleam", "Focus Blast"]),
    P("Dragapult", "Life Orb", "Clear Body", "Dragon", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Dragon Darts", "Phantom Force", "U-turn", "Protect"]),
    P("Talonflame", "Sharp Beak", "Gale Wings", "Flying", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Brave Bird", "Flare Blitz", "Tailwind", "U-turn"]),
    P("Lycanroc-Dusk", "Focus Sash", "Tough Claws", "Rock", "4 HP / 252 Atk / 252 Spe", "Jolly",
      ["Accelerock", "Rock Slide", "Close Combat", "Sucker Punch"]),
],
}


def export(team):
    out = []
    for p in team:
        out.append(f"{p['sp']} @ {p['it']}\nAbility: {p['ab']}\nLevel: 50\nTera Type: {p['te']}\n"
                   f"EVs: {p['ev']}\n{p['na']} Nature\n" + "\n".join(f"- {m}" for m in p['mv']))
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    import json, os, sys
    out_dir = sys.argv[1]
    for group, teams in (("ours", OURS), ("env_a", ENV_A), ("env_b", ENV_B)):
        os.makedirs(os.path.join(out_dir, group), exist_ok=True)
        for name, team in teams.items():
            with open(os.path.join(out_dir, group, name + ".txt"), "w") as f:
                f.write(export(team))
    print("written")
