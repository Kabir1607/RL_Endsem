// Play one random-move battle of our team vs each opponent team, to check every team loads and runs.
const fs = require('fs'), path = require('path');
const {Teams, BattleStream, getPlayerStreams} = require('pokemon-showdown');
const {RandomPlayerAI} = require('pokemon-showdown/dist/sim/tools/random-player-ai');
const root = process.argv[2], fmt = process.argv[3] || 'gen9vgc2025regi';
const pack = f => Teams.pack(Teams.import(fs.readFileSync(f, 'utf8')));
const ours = pack(path.join(root, 'ours', 'ours_perish_trap.txt'));
async function play(oppFile) {
  const streams = getPlayerStreams(new BattleStream());
  const p1 = new RandomPlayerAI(streams.p1), p2 = new RandomPlayerAI(streams.p2);
  void p1.start(); void p2.start();
  let winner = null, turns = 0;
  const done = (async () => { for await (const chunk of streams.omniscient) {
    for (const line of chunk.split('\n')) {
      if (line.startsWith('|turn|')) turns = +line.split('|')[2];
      if (line.startsWith('|win|')) winner = line.split('|')[2];
      if (line.startsWith('|tie')) winner = 'tie';
    }
  }})();
  void streams.omniscient.write(`>start {"formatid":"${fmt}"}\n>player p1 {"name":"ours","team":"${ours}"}\n>player p2 {"name":"opp","team":"${pack(oppFile)}"}`);
  await done;
  return {winner, turns};
}
(async () => {
  for (const g of ['env_a', 'env_b']) for (const f of fs.readdirSync(path.join(root, g)).sort()) {
    const r = await play(path.join(root, g, f));
    console.log(`${g}/${f}: winner=${r.winner} turns=${r.turns}`);
  }
})();
