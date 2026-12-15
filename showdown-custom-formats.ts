// Copy to pokemon-showdown/config/custom-formats.ts, then `node build`, before starting the server.
// Reg I with Terastallization banned for both sides (context.md invariant 4).
export const Formats: import('../sim/dex-formats').FormatList = [
	{
		section: "Perish study",
	},
	{
		name: "[Gen 9] VGC 2025 Reg I No Tera",
		mod: 'gen9',
		gameType: 'doubles',
		searchShow: false,
		challengeShow: true,
		ruleset: ['[Gen 9] VGC 2025 Reg I', 'Terastal Clause'],
	},
];
