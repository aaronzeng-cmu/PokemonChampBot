"use strict";
// Only serialized own/public views reach these unchanged legal-menu scorers.
const Coverage=require('./selfplay_coverage_policy'),Moonblast=require('./selfplay_moonblast_policy');
function pairs(view,policy){return policy==='moonblast'?Moonblast.pairs(view,policy):Coverage.pairs(view,policy);}
module.exports={pairs};
