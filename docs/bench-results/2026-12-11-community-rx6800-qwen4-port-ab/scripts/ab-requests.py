import base64, json, time, urllib.request, sys
URL='http://127.0.0.1:8087/v1/chat/completions'
TOOLS=[{'type':'function','function':{'name':'get_weather','description':'Get the current weather for a city','parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}]
img=base64.b64encode(open('engine/tests/qwen4/data/pic_448.png','rb').read()).decode()
cases=[
 ('text1',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':'Reply with exactly: OK'}],'max_tokens':160,'temperature':0}),
 ('text2',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':'Reply with exactly: OK'}],'max_tokens':160,'temperature':0}),
 ('tool1',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':'What is the weather in Paris? Use the get_weather tool.'}],'tools':TOOLS,'max_tokens':320,'temperature':0}),
 ('tool2',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':'What is the weather in Paris? Use the get_weather tool.'}],'tools':TOOLS,'max_tokens':320,'temperature':0}),
 ('image1',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':[{'type':'text','text':'What is in this image? Answer in one short sentence.'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+img}}]}],'max_tokens':320,'temperature':0}),
]
out={}
for name,payload in cases:
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req,timeout=400) as r: d=json.load(r)
    wall=time.time()-t
    c=d.get('choices',[{}])[0].get('message',{})
    out[name]={'wall_s':round(wall,3),'timings':d.get('timings'),'usage':d.get('usage'),
               'content':(c.get('content') or '')[:200],'tool_calls':c.get('tool_calls'),
               'finish':d.get('choices',[{}])[0].get('finish_reason')}
    print(name,'wall',round(wall,2),'finish',out[name]['finish'],'content',repr(out[name]['content'])[:90],'tools',bool(out[name]['tool_calls']),flush=True)
    json.dump(out,open(sys.argv[1],'w'),indent=2)
