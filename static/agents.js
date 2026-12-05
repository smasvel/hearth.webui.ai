(() => {
  const el = id => document.getElementById(id);
  const app=el('agent-detail')?.closest('.agent-app') || document.querySelector('.agent-app');
  const page=app?.dataset.page || 'list';
  const initialTaskId=app?.dataset.taskId || '';
  let selected = null, task = null, pendingSignature = '', timer;
  let replyInFlight = false;
  let rerunAcceptedAt = 0;
  let editingScheduleId = null;
  let cloneDraft = null;
  let cloneSkills = null;
  let agentLiveTimer=null, agentLiveTaskId=null, agentLivePendingTaskId=null;
  const selectedShareUsers = new Map();
  let shareTaskId = null, shareSearchTimer;
  const active = new Set(['queued', 'running', 'waiting_input', 'verifying', 'pausing', 'stopping']);
  const modelValue = model => JSON.stringify({providerID:model?.providerID || '',id:model?.id || ''});
  async function api(path, body, method='POST') {
    const isForm=body instanceof FormData;
    const r = await fetch(path, body === undefined ? {} : isForm ? {method, body} : {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await r.json();
    if (!r.ok) {
      const error=new Error(data.error || `Request failed (${r.status})`);
      error.status=r.status;
      throw error;
    }
    return data;
  }
  function node(tag, text, parent) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (parent) parent.append(n); return n; }
  function structuredValue(value) {
    if (typeof value !== 'string') return value;
    const trimmed=value.trim();
    if (!trimmed) return value;
    try { return JSON.parse(trimmed); } catch (_) { return value; }
  }
  function readableLabel(value) {
    return String(value).replace(/([a-z0-9])([A-Z])/g,'$1 $2').replace(/[_-]+/g,' ').replace(/^./,c=>c.toUpperCase());
  }
  function readableLines(value, depth=0) {
    const indent='  '.repeat(depth);
    if (Array.isArray(value)) return value.map(item=>`${indent}• ${readableLines(item,depth+1).trimStart()}`).join('\n');
    if (value && typeof value==='object') return Object.entries(value).map(([key,item])=>{
      const label=readableLabel(key);
      if (item && typeof item==='object') return `${indent}${label}:\n${readableLines(item,depth+1)}`;
      return `${indent}${label}: ${item == null ? '—' : String(item)}`;
    }).join('\n');
    return `${indent}${value == null ? '—' : String(value)}`;
  }
  function formatReadable(value) {
    const parsed=structuredValue(value);
    if (parsed && typeof parsed==='object') return readableLines(parsed);
    return parsed == null ? '' : String(parsed);
  }
  function formatToolInput(name, input) {
    if (!input) return '';
    const values=structuredValue(input);
    if (name==='shell' && values && typeof values==='object') {
      const command=values.command ?? values.cmd;
      if(typeof command==='string' && command.trim())return `$ ${command}`;
    }
    return formatReadable(values);
  }
  function retainSavedModel(select, model) {
    if(!select || !model || typeof model.providerID!=='string' || typeof model.id!=='string')return;
    const value=modelValue(model);
    let option=[...select.options].find(item=>item.value===value);
    if(!option) {
      const shortId=String(model.id).replace(/^(?:llamacpp|koboldcpp|flm|opencode)\//i,'').split('/').pop();
      option=new Option(`${shortId || model.id} - ${model.providerID} (unavailable)`,value);
      option.dataset.savedModel='true';
      select.add(option,0);
    }
    option.disabled=false;
    option.title=`Saved from ${model.providerID} (${model.id}); it is no longer in the current model list.`;
    return value;
  }
  function agentDate(value) {
    if(value && typeof value==='object')value=value.completed ?? value.streamed ?? value.created ?? value.updated ?? value.time ?? null;
    if(typeof value==='string' && /^\d+(\.\d+)?$/.test(value))value=Number(value);
    if(typeof value==='number')return new Date(value>1e12 ? value : value*1000);
    return value ? new Date(value) : null;
  }
  function displayTime(value, options={timeStyle:'short'}) {
    const date=agentDate(value);
    return date && Number.isFinite(date.getTime()) ? date.toLocaleString(undefined,options) : '';
  }
  function durationLabel(seconds) {
    if (!Number.isFinite(Number(seconds)) || Number(seconds) < 0) return '';
    let remaining=Math.floor(Number(seconds));
    const hours=Math.floor(remaining/3600); remaining%=3600;
    const minutes=Math.floor(remaining/60), secs=remaining%60;
    return hours ? `${hours}h ${minutes}m ${secs}s` : minutes ? `${minutes}m ${secs}s` : `${secs}s`;
  }
  function newestFirst(events) {
    return [...(events || [])].sort((a,b)=>{
      const at=agentDate(a.time)?.getTime() || 0, bt=agentDate(b.time)?.getTime() || 0;
      return bt-at;
    });
  }
  function button(label, parent, action) { const n = node('button', label, parent); n.className = 'panel-btn'; n.type = 'button'; n.addEventListener('click', action); return n; }
  function show(taskData) {
    if (!el('agent-detail')) return;
    if(task && task.id===taskData.id && rerunAcceptedAt && Date.now()-rerunAcceptedAt<12000 &&
       ['queued','running','verifying'].includes(task.status) && (taskData.run_count||0)<(task.run_count||0)) {
      taskData=task;
    }
    task = taskData; el('agent-detail').hidden = false;
    if(el('agent-rerun-status') && task.status==='queued' && task.run_count>1) {
      el('agent-rerun-status').textContent='Rerun queued. The supervisor will start it shortly.';
    } else if(el('agent-rerun-status') && rerunAcceptedAt && task.run_count>1 && ['running','verifying'].includes(task.status)) {
      el('agent-rerun-status').textContent=task.status==='verifying'?'Rerun is checking its result.':'Rerun started. The agent is working.';
    }
    if(page==='execution') {
      if(!task.shared && active.has(task.status) && agentLiveTaskId!==task.id) connectAgentLivePolling(task.id);
      else if((task.shared || !active.has(task.status)) && agentLiveTaskId===task.id) {
        clearTimeout(agentLiveTimer);agentLiveTimer=null;agentLiveTaskId=null;
      }
    }
    if (el('agent-sharing')) el('agent-sharing').hidden = false;
    if(el('agent-model-change'))el('agent-model-change').hidden=!['pausing','paused','blocked','interrupted'].includes(task.status);
    for (const id of ['agent-pause','agent-resume','agent-stop','agent-delete','agent-send-instructions']) if(el(id))el(id).hidden = false;
    if(el('agent-rerun'))el('agent-rerun').hidden=!['completed','stopped'].includes(task.status);
    const editPanel=el('agent-edit-panel');
    if(editPanel)editPanel.hidden=!['completed','stopped','interrupted','blocked','paused'].includes(task.status);
    const editToggle=el('agent-edit-toggle');
    if(editToggle)editToggle.hidden=!['completed','stopped','interrupted','blocked','paused'].includes(task.status);
    if(el('agent-edit-resubmit'))el('agent-edit-resubmit').hidden=task.status==='paused';
    const editForm=el('agent-edit-form');
    const editFields=['title','goal','assignee','criteria','technical_requirements','memory_notes','html_requirements','result_label','result_platform','verification_command','shell_mode','max_cycles','opencode_steps','verification_timeout'];
    const editDefaults={shell_mode:task.auto_commands ? 'auto' : 'ask',max_cycles:50,opencode_steps:40,verification_timeout:300};
    const editSignature=JSON.stringify([
      ...editFields.map(name=>task[name] ?? (editDefaults[name] ?? '')),
      task.enable_thinking !== false, task.skills || [], task.research_providers || [], task.model || null,
    ]);
    const shouldRefreshEditForm=editForm && (editForm.dataset.loadedTask!==task.id ||
      (editForm.dataset.dirty!=='true' && editForm.dataset.loadedVersion!==editSignature));
    if(shouldRefreshEditForm) {
      for(const name of editFields) {
        if(editForm.elements[name])editForm.elements[name].value=task[name] ?? (editDefaults[name] ?? '');
      }
      editForm.elements.enable_thinking.checked=task.enable_thinking !== false;
      setSelectedSkills(el('agent-edit-skill-picker'), task.skills);
      for(const input of editForm.querySelectorAll('[name="research_provider"]'))input.checked=(task.research_providers || []).includes(input.value);
      const editModel=el('agent-edit-model');
      if(editModel && task.model)editModel.value=retainSavedModel(editModel,task.model);
      editForm.dataset.loadedTask=task.id;
      editForm.dataset.loadedVersion=editSignature;
      editForm.dataset.dirty='false';
      editForm.dataset.modelTask=task.id;
    }
    if(el('agent-reset-cycles'))el('agent-reset-cycles').hidden=!['running','waiting_input','paused','blocked','interrupted'].includes(task.status);
    if(el('agent-prompts'))el('agent-prompts').hidden = false;
    if(el('agent-title'))el('agent-title').textContent = task.title;
    const availability=task.provider_availability;
    const availabilityText=availability ? (availability.next_available_at ? ` · OpenCode available after ${displayTime(availability.next_available_at,{dateStyle:'medium',timeStyle:'short'})}` : ` · OpenCode quota exhausted; reset time not provided`) : '';
    const taskStats=task.status==='completed' ? ` · completed in ${durationLabel(task.completion_duration_s) || 'unknown time'}${task.model_tokens_per_sec ? ` · ${Number(task.model_tokens_per_sec).toLocaleString()} model tokens/s` : ''}` : availabilityText;
    if(el('agent-status'))el('agent-status').textContent = `${task.status}${task.shared ? ' · shared access' : ''} · ${task.assignee} · ${task.cycles}/${task.max_cycles} cycles · ${task.opencode_steps || 40} OpenCode steps/turn${taskStats}`;
    const recentActivity=newestFirst(task.activity);
    const latestActivity=recentActivity[0] || null;
    const latestTime=el('agent-latest-time');
    if(latestTime)latestTime.textContent=displayTime(latestActivity?.time,{dateStyle:'medium',timeStyle:'short'}) || 'No updates yet';
    const liveIndicator=el('agent-live-indicator');
    if(liveIndicator)liveIndicator.hidden=!['queued','running','verifying','waiting_input'].includes(task.status);
    if(el('agent-target'))el('agent-target').textContent = `${task.shared ? 'Shared project' : task.project} · ${task.model.providerID}/${task.model.id}${task.research_providers?.length ? ` · Online research: ${task.research_providers.join(', ')}` : ''}`;
    if (shareTaskId !== task.id) {
      shareTaskId = task.id;
      selectedShareUsers.clear();
      renderShareSelection();
      const ids = task.shared_with || [];
      if (ids.length) {
        const params = new URLSearchParams({ids: ids.join(',')});
        api(`/api/agent-tasks/share-targets?${params}`).then(({users})=>{
          if (shareTaskId !== task.id) return;
          selectedShareUsers.clear();
          for (const user of users) selectedShareUsers.set(user.id,user.username);
          renderShareSelection();
      }).catch(e=>{if(el('agent-share-status'))el('agent-share-status').textContent=e.message;});
      }
    }
    if(el('agent-goal'))el('agent-goal').textContent = (task.goal || '') + (task.criteria ? '\nAcceptance criteria: '+task.criteria : '');
    const originChat = el('agent-origin-chat');
    if (originChat) {
      originChat.hidden = !task.origin_conversation_id;
      if (task.origin_conversation_id) {
        originChat.href = `/?conversation=${encodeURIComponent(task.origin_conversation_id)}`;
      }
    }
    if(el('agent-error'))el('agent-error').textContent = task.error || '';
    if(el('agent-pause'))el('agent-pause').disabled = !active.has(task.status);
    if(el('agent-resume'))el('agent-resume').disabled = !['paused','blocked','interrupted'].includes(task.status);
    if(el('agent-send-instructions'))el('agent-send-instructions').disabled = task.status !== 'running';
    if(el('agent-stop'))el('agent-stop').disabled = ['stopped','completed'].includes(task.status);
    if(el('agent-delete'))el('agent-delete').disabled = active.has(task.status);
    if(el('agent-download'))el('agent-download').hidden = task.status !== 'completed';
    for (const id of ['agent-chat-delivery','agent-steer','agent-private-activity','agent-goal']) {
      if (el(id)) el(id).hidden=Boolean(task.shared);
    }
    if (task.shared) {
      for (const id of [
        'agent-sharing','agent-model-change','agent-pause','agent-resume','agent-stop','agent-delete',
        'agent-rerun','agent-reset-cycles','agent-edit-panel','agent-edit-toggle','agent-prompts','agent-download',
      ]) if (el(id)) el(id).hidden=true;
    }
    const resultHeading=el('agent-result-heading');
    if(resultHeading)resultHeading.textContent=task.completion?'Completed result':task.summary?'Latest agent response':task.error?'No result returned':'Agent response';
    if(el('agent-result-meta'))el('agent-result-meta').textContent=[task.result_label,({web:'Web page · HTML',report:'JSON results · HTML view',document:'Document',general:'General result'})[task.result_platform||'general']].filter(Boolean).join(' · ');
    if(el('agent-result-view-heading'))el('agent-result-view-heading').textContent=task.result_label || 'Results';
    const previewWrap=el('agent-html-preview-wrap'), preview=el('agent-html-preview');
    if(previewWrap&&preview){
      const showPreview=!task.shared && ['web','report'].includes(task.result_platform) && task.status==='completed';
      previewWrap.hidden=!showPreview;
      if(el('agent-result'))el('agent-result').hidden=showPreview && task.result_platform==='report';
      preview.title=`${task.result_label || 'Results'} HTML view`;
      const src=showPreview?`/api/agent-tasks/${encodeURIComponent(task.id)}/preview?run=${encodeURIComponent(task.run_count || 1)}`:'';
      if(preview.dataset.src!==src){preview.dataset.src=src;preview.src=src || 'about:blank';}
    }
    if(el('agent-result')) {
      const resultParts=[];
      if(task.summary)resultParts.push(task.summary);
      if(task.completion && task.completion!==task.summary)resultParts.push(task.completion);
      if(!resultParts.length)resultParts.push(task.error || 'Work is in progress.');
      if(task.verification)resultParts.push(JSON.stringify(task.verification,null,2));
      el('agent-result').textContent=resultParts.join('\n\n');
    }
    if(el('agent-activity'))el('agent-activity').textContent = recentActivity.map(a => `${displayTime(a.time)} ${a.text}`).join('\n');
    const activityFeed=el('agent-activity-feed');
    if(activityFeed) {
      const events=recentActivity;
      const eventSignature=JSON.stringify(events.map(a=>[a.time,a.text]));
      if(activityFeed.dataset.signature!==eventSignature) {
        activityFeed.dataset.signature=eventSignature;
        activityFeed.replaceChildren();
        if(events.length)for(const item of events.slice(0,40)) {
          const row=node('div',undefined,activityFeed);row.className='agent-terminal-line';
          node('span',displayTime(item.time) ? `[${displayTime(item.time)}] ` : '',row).className='agent-terminal-time';
          node('span',item.text,row);
        } else node('p','The agent will post updates here as it works.',activityFeed);
        activityFeed.scrollTop=0;
      }
      if(task.status==='running' && events.length)activityFeed.dataset.live='true';
    }
    const messages = el('agent-messages'); if(!messages)return;
    const displayMessages=task.messages.slice(-30).reverse();
    const signature=JSON.stringify(displayMessages.map(m=>[m.id,m.content]));
    if(messages.dataset.signature===signature){renderPrompts();return;}
    messages.dataset.signature=signature;
    messages.replaceChildren();
    for (const m of displayMessages) {
      if (!m.content.length) continue;
      const head=node('div',undefined,messages);head.className='agent-terminal-prompt';
      node('span',m.type==='assistant'?'agent › ':m.type==='user'?'you › ':'system › ',head);
      for (const p of m.content) {
        if(p.type==='text' && p.text) node('pre',formatReadable(p.text),messages);
        else if(p.type==='tool') {
          const activity=node('details',undefined,messages);activity.className='agent-container-activity';activity.open=true;
          const toolTime=displayTime(p.time || m.time);
          node('summary',`${p.name || 'Container tool'} · ${p.status || p.state || 'update'}${toolTime ? ` · ${toolTime}` : ''}`,activity);
          const toolInput=formatToolInput(p.name,p.input);
          if(toolInput)node('pre',p.name==='shell' ? `Command\n${toolInput}` : `Input\n${toolInput}`,activity);
          if(p.error)node('pre',`Error\n${formatReadable(p.error)}`,activity);
          if(p.output)node('pre',`Output\n${formatReadable(p.output)}`,activity);
          if(!p.input && !p.output && !p.error)node('p','The container has not returned output for this step yet.',activity);
        }
      }
    }
    messages.scrollTop=0;
    renderPrompts();
  }
  function connectAgentLivePolling(taskId) {
    clearTimeout(agentLiveTimer);
    agentLiveTaskId=taskId;
    pollAgentLiveMessages(taskId);
  }
  async function pollAgentLiveMessages(taskId) {
    if(agentLivePendingTaskId===taskId || agentLiveTaskId!==taskId)return;
    agentLivePendingTaskId=taskId;
    try {
      const payload=await api(`/api/agent-tasks/${encodeURIComponent(taskId)}/live-messages`);
      if(task?.id===taskId && active.has(task.status)) {
        if(Array.isArray(task.messages) && task.messages.length &&
           (!Array.isArray(payload.messages) || !payload.messages.length)) {
          payload.messages=task.messages;
        }
        if(Array.isArray(task.activity) && task.activity.length &&
           (!Array.isArray(payload.activity) || !payload.activity.length)) {
          payload.activity=task.activity;
        }
        show({...task,...payload,event_streamed:true});
      }
    } catch(error) {
      if(el('agent-network') && task?.id===taskId) {
        el('agent-network').textContent=`Live agent updates reconnecting: ${error.message}`;
      }
    } finally {
      if(agentLivePendingTaskId===taskId)agentLivePendingTaskId=null;
      if(agentLiveTaskId===taskId && task?.id===taskId && active.has(task.status)) {
        agentLiveTimer=setTimeout(()=>pollAgentLiveMessages(taskId),750);
      }
    }
  }
  async function reply(kind,id,value) {
    if(replyInFlight || !task?.id)return;
    replyInFlight=true;
    const prompts=el('agent-prompts');
    prompts?.querySelectorAll('button,input,select').forEach(control=>{control.disabled=true;});
    try {
      show(await api(`/api/agent-tasks/${task.id}/reply`,{kind,id,value}));
      el('agent-network').textContent='';
    } catch(e) {
      el('agent-network').textContent=e.message;
      prompts?.querySelectorAll('button,input,select').forEach(control=>{control.disabled=false;});
    } finally { replyInFlight=false; }
  }
  function renderPrompts() {
    if(!el('agent-prompts'))return;
    const forms = Array.isArray(task.forms) ? task.forms : [];
    const permissions = Array.isArray(task.permissions) ? task.permissions : [];
    const signature = JSON.stringify([task.id,task.status,forms,permissions]);
    if(replyInFlight)return;
    if (signature === pendingSignature) return; pendingSignature = signature;
    const container = el('agent-prompts'); container.replaceChildren();
    if (task.shared || task.status !== 'waiting_input') return;
    let rendered = 0;
    for (const permission of permissions) {
      if (!permission || !permission.id) continue;
      const card = node('div',undefined,container); card.className='console-card';
      node('h3','Permission required',card); node('pre',`${permission.action || 'The agent requests permission'}\n${(Array.isArray(permission.resources) ? permission.resources : []).join('\n')}\n${permission.message || ''}`.trim(),card);
      button('Allow once',card,()=>reply('permission',permission.id,'once'));
      button('Allow always',card,()=>reply('permission',permission.id,'always'));
      button('Reject',card,()=>reply('permission',permission.id,'reject'));
      rendered++;
    }
    for (const prompt of forms) {
      if (!prompt || !prompt.id) continue;
      const form = node('form',undefined,container); form.className='console-card agent-form'; node('h3',prompt.title || 'Agent question',form);
      const readers = [];
      for (const field of (Array.isArray(prompt.fields) ? prompt.fields : [])) {
        if (field.hidden) continue;
        const label = node('div',undefined,form); label.className='agent-field'; node('span',field.title || field.key,label);
        if (field.description) node('span',field.description,label).className='hint';
        let input;
        if (field.type === 'multiselect') {
          const choices=[];
          for (const option of field.options || []) {
            const row=node('label',undefined,label); const check=node('input',undefined,row); check.type='checkbox';check.checked=(field.default || []).includes(option.value); check.setAttribute('aria-label',option.label);
            node('span',option.label+(option.description ? ' — '+option.description : ''),row);
            choices.push([check,option.value]);
          }
          const custom=field.custom ? node('input',undefined,label) : null;
          if(custom) { custom.className='panel-input'; custom.placeholder='Custom choices, separated by commas'; }
          readers.push(()=>{
            const values=choices.filter(([n])=>n.checked).map(([,v])=>v);
            if(custom && custom.value.trim()) values.push(...custom.value.split(',').map(v=>v.trim()).filter(Boolean));
            if((field.required || field.minItems) && values.length < (field.minItems || 1)) throw new Error('Choose an answer for '+field.key);
            if(field.maxItems !== undefined && values.length > field.maxItems) throw new Error('Too many choices for '+field.key);
            return [field.key,[...new Set(values)]];
          });
          continue;
        }
        if (field.options && !field.custom) {
          input=node('select',undefined,label); node('option','Choose…',input).value='';
          for(const option of field.options) node('option',option.label,input).value=option.value;
        } else {
          input=node('input',undefined,label);
          input.type=field.type === 'boolean' ? 'checkbox' : ['number','integer'].includes(field.type) ? 'number' : 'text';
          if(field.type === 'integer') input.step='1';
          if(field.options) {
            const list=node('datalist',undefined,label);list.id=`choices-${prompt.id}-${readers.length}`;input.setAttribute('list',list.id);
            for(const option of field.options) node('option',option.label,list).value=option.value;
          }
        }
        if(field.type === 'boolean') input.checked=field.default === true;
        else if(field.default !== undefined) input.value=String(field.default);
        if(field.minimum !== undefined) input.min=field.minimum;
        if(field.maximum !== undefined) input.max=field.maximum;
        if(field.minLength !== undefined) input.minLength=field.minLength;
        if(field.maxLength !== undefined) input.maxLength=field.maxLength;
        input.setAttribute('aria-label',field.title || field.key); input.className='panel-input'; if(field.type !== 'boolean') input.required=!!field.required;
        readers.push(()=>{
          if(field.type !== 'boolean' && input.value === '' && !field.required) return null;
          return [field.key,field.type === 'boolean' ? input.checked : ['number','integer'].includes(field.type) ? Number(input.value) : input.value];
        });
      }
      const submit=node('button','Answer and continue',form);submit.type='submit';submit.className='panel-btn';
      button('Dismiss question',form,()=>reply('dismiss',prompt.id,null));
      form.addEventListener('submit',e=>{e.preventDefault();try { reply('form',prompt.id,Object.fromEntries(readers.map(f=>f()).filter(Boolean))); } catch(error) { el('agent-network').textContent=error.message; }});
      rendered++;
    }
    if (!rendered) {
      const card=node('section',undefined,container); card.className='console-card';
      node('h3','The agent is waiting for your input',card);
      node('p','Hearth has not received the question or permission details yet. Refresh this assignment to check for the request.',card);
      button('Refresh request',card,async()=>{try { show(await api(`/api/agent-tasks/${task.id}`)); } catch(e) { el('agent-network').textContent=e.message; }});
    }
  }
  async function refresh() {
    clearTimeout(timer);
    try {
      const list=el('agent-list');
      if(page==='execution' && initialTaskId) {
        const detail=await api('/api/agent-tasks/'+initialTaskId);
        if(!detail.shared && task?.id===initialTaskId && task.event_streamed) {
          if(active.has(detail.status) && Array.isArray(task.messages) && task.messages.length) {
            detail.messages=task.messages;
          } else if(!Array.isArray(detail.messages) || !detail.messages.length) {
            detail.messages=Array.isArray(task.messages) ? task.messages : [];
          }
          if((!Array.isArray(detail.activity) || !detail.activity.length) &&
             Array.isArray(task.activity) && task.activity.length) {
            detail.activity=task.activity;
          }
          detail.event_streamed=true;
        }
        show(detail);
      } else if(list) {
        const {tasks}=await api('/api/agent-tasks');
        list.replaceChildren();
        const count=el('agent-count'); if(count)count.textContent=`${tasks.length} ${tasks.length===1?'assignment':'assignments'}`;
        for(const t of tasks) {
          const cycleText=`${t.cycles || 0}/${t.max_cycles || 0} cycles`;
          const latest=t.latest_activity ? ` · ${t.latest_activity}` : '';
          const card=node('div',undefined,list); card.className='agent-task-card';
          const row=node('div',undefined,card); row.className='agent-task-card-row';
          const link=node('a',undefined,row); link.className='agent-task-card-link'; link.href=`/agents/${t.id}`;
          const top=node('div',undefined,link); top.className='agent-task-card-top';
          node('strong',t.title,top); const badge=node('span',friendlyStatus(t.status),top); badge.className=`agent-status-badge status-${t.status}`;
          const availability=t.provider_availability;
          const availabilityText=availability ? (availability.next_available_at ? ` · OpenCode after ${displayTime(availability.next_available_at,{dateStyle:'medium',timeStyle:'short'})}` : ' · OpenCode quota exhausted; reset time not provided') : '';
          const taskStats=t.status==='completed' ? ` · ${durationLabel(t.completion_duration_s) || 'time unavailable'}${t.model_tokens_per_sec ? ` · ${Number(t.model_tokens_per_sec).toLocaleString()} model tokens/s` : ''}` : availabilityText;
          node('p',`${t.schedule_id ? 'Scheduled · ' : ''}${cycleText}${latest}${taskStats}`,link).className='agent-task-meta';
          if (!t.shared) {
            const clone=button('Clone',row,()=>cloneAgentTask(t.id));
            clone.classList.add('agent-task-clone');
          }
        }
        if(!tasks.length) { const empty=node('div',undefined,list);empty.className='agent-empty';node('strong','No assignments yet',empty);node('p','Create an agent and its progress will appear here.',empty);node('a','Create an agent',empty).href='/agents/new'; }
      }
      if(el('agent-network')?.textContent.endsWith('— reconnecting…')) el('agent-network').textContent='';
    } catch(e) {
      if(page==='execution' && e.status===404) {
        window.location.replace('/agents');
        return;
      }
      if(el('agent-network'))el('agent-network').textContent=e.message+' — reconnecting…';
    }
    if(page==='execution')timer=setTimeout(refresh,2500);
    else if(el('agent-list'))timer=setTimeout(refresh,10000);
  }
  async function cloneAgentTask(taskId) {
    try {
      const source=await api(`/api/agent-tasks/${encodeURIComponent(taskId)}`);
      const draft={
        title:`${source.title} (copy)`.slice(0,120), goal:source.goal, assignee:source.assignee,
        criteria:source.criteria || '', result_label:source.result_label || '',
        result_platform:source.result_platform || 'web', verification_command:source.verification_command || '',
        shell_mode:source.shell_mode || (source.auto_commands ? 'auto' : 'ask'),
        max_cycles:source.max_cycles || 50, opencode_steps:source.opencode_steps || 40,
        verification_timeout:source.verification_timeout || 300,
        enable_thinking:source.enable_thinking !== false, model:source.model,
        skills:source.skills || [],
      };
      sessionStorage.setItem('hearth-agent-clone-draft',JSON.stringify(draft));
      window.location.assign('/agents/new?clone=1');
    } catch(error) {
      if(el('agent-network'))el('agent-network').textContent=`Could not copy task settings: ${error.message}`;
    }
  }
  function friendlyStatus(status) {
    return ({queued:'Starting',running:'Working',waiting_input:'Needs your help',verifying:'Checking the result',pausing:'Pausing',stopping:'Stopping',paused:'Paused',blocked:'Needs review',interrupted:'Interrupted',completed:'Done',stopped:'Stopped'})[status] || status;
  }
  function localDate(value) { return value ? new Date(value*1000).toLocaleString() : 'Not run yet'; }
  async function refreshSchedules() {
    try {
      const {schedules}=await api('/api/agent-schedules');
      const list=el('agent-schedule-list'); if(!list)return; list.replaceChildren();
      for (const schedule of schedules) {
        const card=node('div',undefined,list); card.className='agent-task-card';
        const scheduledTitle=schedule.task_title || schedule.project_name || schedule.assignment?.title || 'Agent assignment';
        node('strong',scheduledTitle,card);
        const timeLabel=schedule.run_time ? ` · at ${schedule.run_time} ${schedule.timezone}` : '';
        node('p',`${schedule.enabled ? 'Enabled' : 'Paused'} · every ${schedule.interval_value} ${schedule.interval_unit}${timeLabel} · next run ${localDate(schedule.next_run_at)}`,card).className='model-meta';
        if(schedule.last_run_at) node('p',`Last run ${localDate(schedule.last_run_at)}${schedule.last_task_id ? ` · assignment ${schedule.last_task_id.slice(0,8)}` : ''}`,card).className='model-meta';
        if(schedule.last_error) node('p',schedule.last_error,card).className='test-result-fail';
        button('Edit schedule',card,()=>{
          const form=el('agent-schedule-form'), details=document.querySelector('.agent-schedule-create');
          if(!form)return;
          editingScheduleId=schedule.id;
          if(details)details.open=true;
          form.elements.task_id.disabled=true;
          form.elements.task_id.value=schedule.task_id;
          form.elements.interval_value.value=schedule.interval_value;
          form.elements.interval_unit.value=schedule.interval_unit;
          form.elements.run_time.value=schedule.run_time || '';
          form.elements.timezone.value=schedule.timezone || browserTimezone;
          intervalSelect?.dispatchEvent(new Event('change'));
          el('agent-schedule-create').textContent='Save schedule';
          el('agent-schedule-cancel').hidden=false;
          form.scrollIntoView({behavior:'smooth',block:'center'});
        });
        button(schedule.enabled ? 'Pause schedule' : 'Resume schedule',card,async()=>{
          try { await api(`/api/agent-schedules/${schedule.id}`,{enabled:!schedule.enabled},'PATCH'); await refreshSchedules(); }
          catch(error) { el('agent-schedule-status').textContent=error.message; }
        });
        button('Delete schedule',card,async()=>{
          if(!window.confirm(`Delete recurring schedule for “${scheduledTitle}”? The agent assignment will remain.`)) return;
          try { await api(`/api/agent-schedules/${schedule.id}`,{},'DELETE'); await refreshSchedules(); }
          catch(error) { el('agent-schedule-status').textContent=error.message; }
        });
      }
      if(!schedules.length) node('p','No recurring schedules yet.',list);
    } catch(error) { el('agent-schedule-status').textContent=error.message; }
  }
  async function loadScheduleProjects() {
    const select=el('agent-schedule-project'); if(!select)return;
    try {
      const {tasks}=await api('/api/agent-tasks');
      const eligible=tasks.filter(item=>!item.shared && ['queued','running','waiting_input','verifying','paused','blocked','interrupted','completed','stopped'].includes(item.status));
      for(const task of eligible) {
        const option=document.createElement('option'); option.value=task.id; option.textContent=`${task.title} · ${friendlyStatus(task.status)}`; select.append(option);
      }
      const requestedTask = new URLSearchParams(location.search).get('task');
      if (requestedTask && eligible.some(item => item.id === requestedTask)) {
        select.value = requestedTask;
        const form = el('agent-schedule-form');
        const details = form.closest('details');
        if (details) details.open = true;
        form.elements.run_time.value = eligible.find(item => item.id === requestedTask)?.suggested_daily_time || '';
      }
      if(!eligible.length) {
        const option=document.createElement('option'); option.value=''; option.textContent='Create an assignment first'; option.disabled=true; select.append(option);
      }
    } catch(error) { if(el('agent-schedule-status'))el('agent-schedule-status').textContent=error.message; }
  }
  el('agent-schedule-form')?.addEventListener('submit',async event=>{
    event.preventDefault();
    const form=event.currentTarget, values=Object.fromEntries(new FormData(form));
    values.timezone=values.timezone || browserTimezone;
    const multiplier={minutes:60,hours:3600,days:86400,weeks:604800}[values.interval_unit];
    values.interval_value=Number(values.interval_value); values.interval_seconds=values.interval_value*multiplier;
    if(!Number.isInteger(values.interval_seconds) || values.interval_seconds<300 || values.interval_seconds>31536000) {
      el('agent-schedule-status').textContent='Choose a repeat interval from 5 minutes through 365 days.'; return;
    }
    const submit=el('agent-schedule-create'); submit.disabled=true;
    try {
      const updated=editingScheduleId;
      const saved=updated
        ? await api(`/api/agent-schedules/${updated}`,values,'PUT')
        : await api('/api/agent-schedules',values);
      el('agent-schedule-status').textContent=`Schedule ${updated?'updated':'created'}. Next run: ${localDate(saved.next_run_at)}.`;
      editingScheduleId=null; form.reset(); if(timezoneInput)timezoneInput.value=browserTimezone;
      form.elements.task_id.disabled=false;
      el('agent-schedule-create').textContent='Create schedule'; el('agent-schedule-cancel').hidden=true;
      await refreshSchedules();
    } catch(error) { el('agent-schedule-status').textContent=error.message; }
    finally { submit.disabled=false; }
  });
  el('agent-schedule-cancel')?.addEventListener('click',()=>{
    const form=el('agent-schedule-form'); editingScheduleId=null; form?.reset();
    if(form)form.elements.task_id.disabled=false;
    if(timezoneInput)timezoneInput.value=browserTimezone;
    el('agent-schedule-create').textContent='Create schedule'; el('agent-schedule-cancel').hidden=true;
  });
  const browserTimezone=Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
  const timezoneInput=document.querySelector('#agent-schedule-form [name="timezone"]');
  if(timezoneInput)timezoneInput.value=browserTimezone;
  const intervalSelect=document.querySelector('#agent-schedule-form [name="interval_unit"]');
  const runTimeInput=document.querySelector('#agent-schedule-form [name="run_time"]');
  if(intervalSelect && runTimeInput) {
    const updateRunTime=()=>{const eligible=['days','weeks'].includes(intervalSelect.value);runTimeInput.disabled=!eligible;runTimeInput.title=eligible?'Optional local time of day for the recurring run.':'Choose days or weeks to set a time of day.';};
    intervalSelect.addEventListener('change',updateRunTime);updateRunTime();
  }
  el('agent-create')?.addEventListener('submit',async e=>{
    e.preventDefault();const form=e.currentTarget;const values=Object.fromEntries(new FormData(form));
    values.enable_thinking=form.elements.enable_thinking.checked;
    values.model=JSON.parse(el('agent-model').value);values.max_cycles=Number(values.max_cycles);values.opencode_steps=Number(values.opencode_steps);values.verification_timeout=Number(values.verification_timeout);values.shell_mode=form.elements.shell_mode.value;
    values.skills=selectedSkills(el('agent-skill-picker'));
    values.research_providers=[...form.querySelectorAll('[name="research_provider"]:checked')].map(input=>input.value);
    values.research_keys=Object.fromEntries(['exa','firecrawl','parallel','tavily','tinyfish'].map(provider=>[provider,form.elements[`research_key_${provider}`].value]));
    for(const provider of ['exa','firecrawl','parallel','tavily','tinyfish'])delete values[`research_key_${provider}`];
    const archive=values.project_archive;delete values.project_archive;
    const payload=new FormData();payload.append('assignment',JSON.stringify(values));
    if(archive instanceof File && archive.size)payload.append('project_archive',archive,archive.name);
    el('agent-assign').disabled=true;
    if(archive instanceof File && archive.size)el('agent-create-status').textContent='Uploading the project ZIP to PostgreSQL; large archives may take a while…';
    try {
      const created=await api('/api/agent-tasks',payload);
      if (created.origin_conversation_id) {
        sessionStorage.setItem('hearth-current-chat', created.origin_conversation_id);
      }
      window.location.assign(`/agents/${created.id}`);
    }
    catch(error){el('agent-create-status').textContent=error.message;}
    finally{if(el('agent-assign'))el('agent-assign').disabled=false;}
  });
  el('agent-link-chat')?.addEventListener('toggle', async event => {
    if (!event.currentTarget.open) return;
    const select = el('agent-link-chat-form').elements.conversation_id;
    const status = el('agent-link-chat-status');
    try {
      const {conversations} = await api('/api/conversations');
      select.replaceChildren(new Option('Choose a chat', ''));
      for (const chat of conversations) {
        select.add(new Option(chat.title, chat.id, false, chat.id === task?.origin_conversation_id));
      }
      status.textContent = conversations.length ? '' : 'Create a conversation in Chat first.';
    } catch (error) {
      status.textContent = error.message;
    }
  });
  el('agent-link-chat-form')?.addEventListener('submit', async event => {
    event.preventDefault();
    if (!task) return;
    const id = task.id;
    const conversationId = event.currentTarget.elements.conversation_id.value;
    const status = el('agent-link-chat-status');
    try {
      await api(`/api/agent-tasks/${encodeURIComponent(id)}/chat`, {conversation_id: conversationId}, 'PATCH');
      const link = el('agent-origin-chat');
      link.href = `/?conversation=${encodeURIComponent(conversationId)}`;
      link.hidden = false;
      status.textContent = 'Linked. The assignment result is available in Chat.';
    } catch (error) {
      status.textContent = error.message;
    }
  });
  if(page==='new' && new URLSearchParams(window.location.search).has('clone')) {
    try {
      cloneDraft=JSON.parse(sessionStorage.getItem('hearth-agent-clone-draft') || 'null');
      sessionStorage.removeItem('hearth-agent-clone-draft');
      const form=el('agent-create');
      if(cloneDraft && form) {
        for(const name of ['title','goal','assignee','criteria','technical_requirements','memory_notes','html_requirements','result_label','result_platform','verification_command','shell_mode','max_cycles','opencode_steps','verification_timeout']) {
          if(form.elements[name] && cloneDraft[name] != null)form.elements[name].value=cloneDraft[name];
        }
        form.elements.enable_thinking.checked=cloneDraft.enable_thinking !== false;
        for(const input of form.querySelectorAll('[name="research_provider"]'))input.checked=(cloneDraft.research_providers || []).includes(input.value);
        cloneSkills = cloneDraft.skills || [];
        if(el('agent-create-status'))el('agent-create-status').textContent='Copied task settings into a new assignment. Review them before starting; the new task will have a separate project workspace.';
      }
    } catch(error) {
      if(el('agent-create-status'))el('agent-create-status').textContent='The copied task settings could not be loaded. You can still create a new assignment.';
    }
  }
  el('agent-steer')?.addEventListener('submit',async e=>{
    e.preventDefault();
    try { show(await api(`/api/agent-tasks/${task.id}/steer`,{text:el('agent-steering').value}));el('agent-steering').value=''; }
    catch(error) { el('agent-network').textContent=error.message; }
  });
  for(const action of ['pause','resume','stop','reset-cycles']) el('agent-'+action)?.addEventListener('click',async()=>{
    if(action==='reset-cycles' && !window.confirm('Reset this assignment’s work-cycle count to zero? Review the latest response before continuing.'))return;
    try { show(await api(`/api/agent-tasks/${task.id}/control`,{action})); }
    catch(e){el('agent-network').textContent=e.message;}
  });
  el('agent-rerun')?.addEventListener('click',async()=>{
    if(!task || !['completed','stopped'].includes(task.status) || !window.confirm('Run this assignment again from its latest saved project files? The original activity will remain in its history.'))return;
    const button=el('agent-rerun');
    button.disabled=true;
    const status=el('agent-rerun-status');
    if(status)status.textContent='Submitting rerun…';
    try {
      const rerun=await api(`/api/agent-tasks/${task.id}/rerun`,{},'POST');
      rerunAcceptedAt=Date.now();
      if(status)status.textContent=rerun.status==='queued'?'Rerun queued. The supervisor will start it shortly.':`Rerun accepted (${rerun.status}).`;
      show(rerun);
    }
    catch(e){if(status)status.textContent=`Rerun could not start: ${e.message}`;}
    finally {button.disabled=false;}
  });
  el('agent-change-model')?.addEventListener('click',async()=>{
    try {
      const model=JSON.parse(el('agent-resume-model').value);
      show(await api(`/api/agent-tasks/${task.id}/model`,{model},'PATCH'));
      el('agent-model-status').textContent='Model saved. Continue the assignment when ready.';
    } catch(error) { el('agent-model-status').textContent=error.message; }
  });
  el('agent-delete')?.addEventListener('click',async()=>{
    if(!task || !window.confirm(`Delete “${task.title}” and its assignment history?`)) return;
    try { await fetch(`/api/agent-tasks/${task.id}`,{method:'DELETE',headers:{'X-CSRF-Token':document.querySelector('meta[name="csrf-token"]').content}}).then(async r=>{const d=await r.json();if(!r.ok)throw new Error(d.error||'Delete failed');return d;});selected=null;task=null;el('agent-detail').hidden=true;await refresh(); }
    catch(e){el('agent-network').textContent=e.message;}
  });
  el('agent-download')?.addEventListener('click',()=>{if(task) window.location.assign(`/api/agent-tasks/${task.id}/download`);});
  if(el('agent-model') || el('agent-resume-model') || el('agent-edit-model')) api('/api/agent-tasks/models').then(({models})=>{
    for(const m of models) {
      const value=modelValue(m);
      const label=m.display_label || m.name || `${m.short_name || m.id} - ${m.providerID}`;
      for(const select of [el('agent-model'),el('agent-resume-model'),el('agent-edit-model')].filter(Boolean)) {
        let option=[...select.options].find(item=>item.value===value);
        if(!option) { option=node('option',label,select); option.value=value; }
        option.textContent=label+(m.usable === false ? ' — needs larger context' : '');
        option.disabled=m.usable === false; option.title=m.reason || `${label} (${m.id})`;
        if(select===el('agent-edit-model') && task?.model && value===modelValue(task.model)) {
          option.disabled=false;
          if(m.usable===false)option.textContent=label+' — saved model (needs larger context)';
          delete option.dataset.savedModel;
        }
      }
    }
    const availableSelect=el('agent-model') || el('agent-resume-model');
    const available=availableSelect ? [...availableSelect.options].filter(o=>!o.disabled) : [];
    const loaded=models.find(m=>m.loaded && m.usable !== false);
    const preferred=loaded ? available.find(o=>{const value=JSON.parse(o.value);return value.id===loaded.id && value.providerID===loaded.providerID;}) : null;
    if(el('agent-model'))(preferred || available[0] || {}).selected=true;
    if(el('agent-resume-model')) {
      const current=modelValue(task?.model);
      el('agent-resume-model').value=(preferred || ([...el('agent-resume-model').options].find(o=>o.value===current && !o.disabled)) || available[0] || {}).value || '';
    }
    if(el('agent-edit-model') && task?.model && el('agent-edit-form')?.dataset.dirty!=='true') {
      el('agent-edit-model').value=retainSavedModel(el('agent-edit-model'),task.model);
      const editForm=el('agent-edit-form');
      if(editForm)editForm.dataset.modelTask=task.id;
    }
    if(el('agent-model') && cloneDraft?.model) {
      const cloneModel=modelValue(cloneDraft.model);
      if([...el('agent-model').options].some(option=>option.value===cloneModel && !option.disabled))el('agent-model').value=cloneModel;
      else if(el('agent-create-status'))el('agent-create-status').textContent='Copied task settings. Its saved model is unavailable; choose an available model before starting.';
      cloneDraft=null;
    }
    if(!models.some(m=>m.usable !== false)) throw new Error('Configure a local model in OpenCode first.');
  }).catch(e=>{
    if(el('agent-create-status'))el('agent-create-status').textContent=e.message;
    if(el('agent-assign'))el('agent-assign').disabled=true;
    if(el('agent-schedule-create'))el('agent-schedule-create').disabled=true;
    const editModel=el('agent-edit-model');
    if(editModel && task?.model && el('agent-edit-form')?.dataset.dirty!=='true')editModel.value=retainSavedModel(editModel,task.model);
    if(el('agent-edit-status'))el('agent-edit-status').textContent=`Available models could not be loaded. The task’s saved model is retained; ${e.message}`;
  });
  function readEditValues(form) {
    const values=Object.fromEntries(new FormData(form));
    values.model=JSON.parse(values.model);
    values.max_cycles=Number(values.max_cycles);
    values.opencode_steps=Number(values.opencode_steps);
    values.verification_timeout=Number(values.verification_timeout);
    values.enable_thinking=form.elements.enable_thinking.checked;
    values.skills=selectedSkills(el('agent-edit-skill-picker'));
    values.research_providers=[...form.querySelectorAll('[name="research_provider"]:checked')].map(input=>input.value);
    values.research_keys=Object.fromEntries(['exa','firecrawl','parallel','tavily','tinyfish'].map(provider=>[provider,form.elements[`research_key_${provider}`].value]));
    for(const provider of ['exa','firecrawl','parallel','tavily','tinyfish'])delete values[`research_key_${provider}`];
    return values;
  }
  async function saveEditedTask(resubmit) {
    if(!task || !['completed','stopped','interrupted','blocked'].includes(task.status))return;
    if(resubmit && !window.confirm('Save these task details and resubmit from the latest saved project files? Existing code and activity history will be retained.'))return;
    const form=el('agent-edit-form'), status=el('agent-edit-status');
    const saveButton=el('agent-edit-save'), resubmitButton=el('agent-edit-resubmit');
    let values;
    try { values=readEditValues(form); }
    catch(error) { status.textContent=`Choose an available model before saving: ${error.message}`;return; }
    const archive=values.project_archive;delete values.project_archive;
    const payload=new FormData();payload.append('assignment',JSON.stringify(values));
    if(archive instanceof File && archive.size)payload.append('project_archive',archive,archive.name);
    saveButton.disabled=true;resubmitButton.disabled=true;
    status.textContent=archive instanceof File && archive.size ?
      'Uploading the project ZIP and saving changes…' : resubmit?'Saving changes and queuing the task…':'Saving task details…';
    try {
      const updated=await api(resubmit?`/api/agent-tasks/${task.id}/edit-rerun`:`/api/agent-tasks/${task.id}/settings`,payload,resubmit?'POST':'PATCH');
      if(archive instanceof File && archive.size)form.elements.project_archive.value='';
      form.dataset.dirty='false';
      show(updated);
      if(resubmit) {
        rerunAcceptedAt=Date.now();
        if(el('agent-rerun-status'))el('agent-rerun-status').textContent='Task resubmitted from the existing project workspace.';
        status.textContent='';
      } else status.textContent=archive instanceof File && archive.size ?
        'ZIP saved. Its files will merge into the project on the next run; the task was not resubmitted.' :
        'Changes saved. The task has not been resubmitted.';
    } catch(error) { status.textContent=`${resubmit?'Could not resubmit':'Could not save'}: ${error.message}`; }
    finally { saveButton.disabled=false;resubmitButton.disabled=false; }
  }
  for(const eventName of ['input','change'])el('agent-edit-form')?.addEventListener(eventName,()=>{
    el('agent-edit-form').dataset.dirty='true';
  });
  el('agent-edit-form')?.addEventListener('submit',event=>{
    event.preventDefault();
    saveEditedTask(false);
  });
  el('agent-edit-resubmit')?.addEventListener('click',()=>saveEditedTask(true));
  el('agent-edit-toggle')?.addEventListener('click',()=>{
    const panel=el('agent-edit-panel');
    if(!panel)return;
    panel.open=true;
    panel.scrollIntoView({behavior:'smooth',block:'start'});
    el('agent-edit-form')?.elements.title?.focus({preventScroll:true});
  });
  function renderShareSelection() {
    const selectedBox=el('agent-share-selected');
    if (!selectedBox) return;
    selectedBox.replaceChildren();
    for (const [id,username] of selectedShareUsers) {
      const chip=button(`${username} ×`,selectedBox,()=>{selectedShareUsers.delete(id);renderShareSelection();});
      chip.className='panel-btn';
      chip.setAttribute('aria-label',`Remove ${username}`);
    }
  }
  if (el('agent-save-shares') && el('agent-share-search') && el('agent-share-results') && el('agent-share-status')) {
    const search=el('agent-share-search'), results=el('agent-share-results');
    const searchUsers=async()=>{
      const q=search.value.trim(); results.replaceChildren();
      if(q.length<2){node('span','Type at least 2 characters to search.',results);return;}
      try {
        const params=new URLSearchParams({q});
        const {users}=await api(`/api/agent-tasks/share-targets?${params}`);
        if(search.value.trim()!==q)return;
        if(!users.length){node('span','No matching users with Agent access.',results);return;}
        let matches=0;
        for(const user of users){
          if(selectedShareUsers.has(user.id))continue;
          matches++;
          button(user.username,results,()=>{selectedShareUsers.set(user.id,user.username);renderShareSelection();searchUsers();});
        }
        if(!matches)node('span','All matching users are already selected.',results);
      } catch(e) { el('agent-share-status').textContent=e.message; }
    };
    search.addEventListener('input',()=>{clearTimeout(shareSearchTimer);shareSearchTimer=setTimeout(searchUsers,250);});
    el('agent-save-shares').addEventListener('click',async()=>{
      if (!task || task.shared) return;
      const user_ids=[...selectedShareUsers.keys()];
      try {
        const response=await fetch(`/api/agent-tasks/${task.id}/shares`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_ids})});
        const data=await response.json(); if(!response.ok) throw new Error(data.error || 'Could not save sharing');
        selectedShareUsers.clear(); for(const user of data.shared_with)selectedShareUsers.set(user.id,user.username); renderShareSelection();
        el('agent-share-status').textContent=data.shared_with.length ? `Shared with ${data.shared_with.map(user=>user.username).join(', ')}.` : 'Sharing removed.';
      } catch(error) { el('agent-share-status').textContent=error.message; }
    });
  }
  if(el('agent-schedule-list')) { loadScheduleProjects(); refreshSchedules(); setInterval(refreshSchedules,30000); }
  if(el('agent-list') || page==='execution') refresh();

  // --- Agent skills: library management and assignment pickers ---
  let editingSkillId = null;
  const skillCache = [];

  async function refreshSkills() {
    const list = el('agent-skill-list');
    if (!list) return;
    let skills = [];
    try { ({skills} = await api('/api/agent-skills')); }
    catch(error) { el('agent-skill-status').textContent = error.message; return; }
    skillCache.length = 0; skillCache.push(...skills);
    if(el('agent-skill-count')) el('agent-skill-count').textContent = skills.length ? `${skills.length} saved` : '';
    list.replaceChildren();
    if(!skills.length) { node('p','No skills yet. Add one above, upload a file, or download one from a URL.',list); return; }
    for(const skill of skills) list.append(skillCard(skill));
  }

  function skillCard(skill) {
    const card = node('article','',null); card.className='agent-task-card agent-skill-row'; card.dataset.skillId=skill.id;
    const top = node('div','',card); top.className='agent-skill-row-top';
    node('strong',skill.name,top);
    if(skill.description) node('span',skill.description,top).className='hint';
    node('span',`Updated ${localDate(skill.updated_at)}`,top).className='hint';
    const controls = node('div','',card); controls.className='agent-controls';
    button('Edit',controls,()=>beginSkillEdit(skill));
    button('Download',controls,()=>{ window.location.assign(`/api/agent-skills/${encodeURIComponent(skill.id)}/download`); });
    button('Delete',controls,async()=>{
      if(!window.confirm(`Delete the skill “${skill.name}”? Assignments using it will no longer install it on their next run.`))return;
      try { await api(`/api/agent-skills/${encodeURIComponent(skill.id)}`,{},'DELETE'); await refreshSkills(); }
      catch(error) { el('agent-skill-status').textContent=error.message; }
    });
    return card;
  }

  function beginSkillEdit(skill) {
    const form = el('agent-skill-form');
    if(!form) return;
    editingSkillId = skill.id;
    const details = el('agent-skill-create'); if(details) details.open = true;
    form.elements.name.value = skill.name;
    form.elements.description.value = skill.description || '';
    form.elements.body.value = skill.body || '';
    if(el('agent-skill-save')) el('agent-skill-save').textContent = 'Save changes';
    if(el('agent-skill-cancel')) el('agent-skill-cancel').hidden = false;
    form.scrollIntoView({behavior:'smooth',block:'start'});
  }

  function resetSkillForm() {
    const form = el('agent-skill-form');
    if(!form) return;
    editingSkillId = null;
    form.reset();
    if(el('agent-skill-save')) el('agent-skill-save').textContent = 'Add skill';
    if(el('agent-skill-cancel')) el('agent-skill-cancel').hidden = true;
  }

  el('agent-skill-form')?.addEventListener('submit',async event=>{
    event.preventDefault();
    const form = event.currentTarget, status = el('agent-skill-status');
    const payload = Object.fromEntries(new FormData(form));
    const save = el('agent-skill-save'); save.disabled = true;
    try {
      const saved = editingSkillId
        ? await api(`/api/agent-skills/${encodeURIComponent(editingSkillId)}`,payload,'PATCH')
        : await api('/api/agent-skills',payload);
      status.textContent = editingSkillId ? `Skill “${saved.name}” updated.` : `Skill “${saved.name}” added.`;
      resetSkillForm(); await refreshSkills();
    } catch(error) { status.textContent = error.message; }
    finally { save.disabled = false; }
  });
  el('agent-skill-cancel')?.addEventListener('click',()=>{ resetSkillForm(); if(el('agent-skill-status'))el('agent-skill-status').textContent=''; });
  el('agent-skill-upload')?.addEventListener('submit',async event=>{
    event.preventDefault();
    const form = event.currentTarget, status = el('agent-skill-import-status');
    const submit = form.querySelector('button[type=submit]'); submit.disabled = true;
    try {
      const result = await fetch('/api/agent-skills/upload',{method:'POST',body:new FormData(form)}).then(async r=>{
        const data = await r.json(); if(!r.ok) throw new Error(data.error || 'Upload failed'); return data;
      });
      status.textContent = result.message; await refreshSkills(); form.reset();
    } catch(error) { status.textContent = error.message; }
    finally { submit.disabled = false; }
  });
  el('agent-skill-import')?.addEventListener('submit',async event=>{
    event.preventDefault();
    const form = event.currentTarget, status = el('agent-skill-import-status');
    const submit = form.querySelector('button[type=submit]'); submit.disabled = true; status.textContent='Downloading skill…';
    try {
      const result = await api('/api/agent-skills/import-url',{url:form.elements.url.value.trim()});
      status.textContent = result.message; form.reset(); await refreshSkills();
    } catch(error) { status.textContent = error.message; }
    finally { submit.disabled = false; }
  });
  if(el('agent-skill-list')) refreshSkills();

  async function loadSkillOptions() {
    if(!skillCache.length) {
      try { const {skills} = await api('/api/agent-skills'); skillCache.length = 0; skillCache.push(...skills); }
      catch(error) { return; }
    }
    for(const container of [el('agent-skill-picker'), el('agent-edit-skill-picker')].filter(Boolean)) {
      container.replaceChildren();
      if(!skillCache.length) { node('span','No skills yet — add them on the Skills page.',container); continue; }
      for(const skill of skillCache) {
        const label = node('label','',container); label.className='agent-checkbox';
        const box = document.createElement('input'); box.type='checkbox'; box.value=skill.name;
        box.dataset.skillName=skill.name; label.append(box);
        label.append(document.createTextNode(` ${skill.name}${skill.description ? ' — '+skill.description : ''}`));
      }
    }
  }
  function setSelectedSkills(container, names) {
    if(!container) return;
    const selected = new Set(names || []);
    for(const box of container.querySelectorAll('input[type=checkbox]')) box.checked = selected.has(box.value);
  }
  function selectedSkills(container) {
    return container ? [...container.querySelectorAll('input[type=checkbox]:checked')].map(box=>box.value) : [];
  }
  if(el('agent-skill-picker') || el('agent-edit-skill-picker')) loadSkillOptions().then(()=>{
    if(el('agent-skill-picker') && cloneSkills) setSelectedSkills(el('agent-skill-picker'), cloneSkills);
    if(el('agent-edit-skill-picker') && task?.skills) setSelectedSkills(el('agent-edit-skill-picker'), task.skills);
  });
})();
