"use strict";
const Module=require('node:module'),path=require('node:path');
const {preflight}=require('./selfplay_moonblast_driver');
function source(){
 const text=require('./selfplay_coverage_oracle').source(),old='require("./selfplay_coverage_policy")';
 if(text.split(old).length!==2)throw Error('Moonblast policy import drift');
 return text.replace(old,'require("./selfplay_moonblast_policy")');
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
