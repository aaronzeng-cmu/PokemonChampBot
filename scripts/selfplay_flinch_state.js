"use strict";
const Base=require('./selfplay_effects_state'),Inspector=require('./selfplay_flinch_inspector'),states=new WeakMap();
function attachGen5(e,startup,getTrace,getChannel,record){
 const c={words:0};states.set(e,c);const result=Base.attachGen5(e,startup,getTrace,getChannel,w=>{c.words++;record(w);});
 c.inspector=Inspector.attach(e,process.argv[2],()=>c.words);return result;
}
function flinch(e){const c=states.get(e);if(!c)throw Error('Missing normal flinch observer');return c.inspector.drain();}
function close(e){const c=states.get(e);c.inspector.close();Base.close(e);states.delete(e);}
module.exports={...Base,attachGen5,flinch,close};
