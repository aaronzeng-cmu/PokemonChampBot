"use strict";
const Module=require('node:module'),path=require('node:path'),{preflight}=require('./selfplay_campaign_driver');
function source(){let text=require('./selfplay_flinch_oracle').source();
 const a='const Coverage=require("./selfplay_coverage_policy");',b='const Coverage=require("./selfplay_campaign_policy");';
 if(text.split(a).length!==2)throw Error('Campaign policy adapter drift');return text.replace(a,b);
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
