// Validate every team file against Showdown's own VGC validators, and check the study's rules.
const fs = require('fs'), path = require('path');
const {Teams, TeamValidator, Dex} = require('pokemon-showdown');
const root = process.argv[2];
const formats = ['gen9vgc2024regg', 'gen9vgc2025regi', 'gen9vgc2025reginotera'];
const PIVOT = ['uturn','voltswitch','flipturn','partingshot','teleport','batonpass','shedtail','chillyreception'];
const FORCE = ['roar','whirlwind','dragontail','circlethrow'];
const ANTI = ['taunt','encore','imprison'];
const ESCAPE_ITEMS = ['shedshell','ejectbutton','ejectpack','redcard'];
const ESCAPE_ABIL = ['soundproof','emergencyexit','wimpout','shadowtag'];
let bad = 0;
for (const group of ['ours','env_a','env_b']) {
  for (const f of fs.readdirSync(path.join(root, group)).sort()) {
    const team = Teams.import(fs.readFileSync(path.join(root, group, f), 'utf8'));
    const problems = [];
    for (const fmt of formats) {
      const errs = TeamValidator.get(fmt).validateTeam(team);
      if (errs) problems.push(`${fmt}: ${errs.join(' | ')}`);
    }
    // Study rules
    const counters = [];
    for (const s of team) {
      const sp = Dex.species.get(s.species);
      const moves = s.moves.map(m => Dex.moves.get(m).id);
      if (sp.types.includes('Ghost')) counters.push(`${s.species}: Ghost type`);
      for (const m of moves) {
        if (PIVOT.includes(m)) counters.push(`${s.species}: pivot ${m}`);
        if (FORCE.includes(m)) counters.push(`${s.species}: forces switch ${m}`);
        if (ANTI.includes(m)) counters.push(`${s.species}: ${m}`);
        if (m === 'suckerpunch') counters.push(`${s.species}: Sucker Punch`);
      }
      if (ESCAPE_ITEMS.includes(Dex.items.get(s.item).id)) counters.push(`${s.species}: item ${s.item}`);
      if (ESCAPE_ABIL.includes(Dex.abilities.get(s.ability).id)) counters.push(`${s.species}: ability ${s.ability}`);
    }
    const species = team.map(s => s.species).join(', ');
    let status = 'OK';
    if (team.length !== 4) problems.push(`team has ${team.length} Pokemon`);
    if (group === 'env_a' && counters.length) problems.push(`Env A team has counters: ${counters.join('; ')}`);
    if (group === 'env_b' && counters.length < 2) problems.push(`Env B team has fewer than 2 counters: ${counters.join('; ')}`);
    if (problems.length) { status = 'FAIL'; bad++; }
    console.log(`[${status}] ${group}/${f}  (${species})`);
    if (group === 'env_b') console.log(`      counters: ${counters.join('; ')}`);
    for (const p of problems) console.log(`      ${p}`);
  }
}
console.log(bad ? `${bad} team(s) failed` : 'all teams passed');
