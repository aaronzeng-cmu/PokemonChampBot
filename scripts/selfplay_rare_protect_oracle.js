"use strict";
const Module=require('node:module'),path=require('node:path');
const {preflight}=require('./selfplay_rare_protect_driver');
function source(){
 let text=require('./selfplay_coverage_oracle').source();
 const old='require("./selfplay_coverage_policy")';
 if(text.split(old).length!==2)throw Error('Rare Protect policy import drift');
 return text.replace(old,'require("./selfplay_rare_protect_policy")');
}
if(require.main===module){preflight();const m=new Module(path.join(__dirname,'selfplay_gen5_oracle.js'),module);m.filename=path.join(__dirname,'selfplay_gen5_oracle.js');m.paths=module.paths;m._compile(source(),m.filename);}
module.exports={source};
