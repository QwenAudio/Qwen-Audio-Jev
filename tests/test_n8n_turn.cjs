// Exercise the actual n8n Code nodes without starting n8n or sending requests.
const test = require('node:test');
const assert = require('node:assert/strict');
const flow = require('../examples/tasks/turn_completion/n8n-turn.json');
const node = name => flow.nodes.find(n => n.name === name);
const run = name => new Function('$json', '$', node(name).parameters.jsCode);
const clips = run('Public clips')();
const decode = run('Read turn');
const read = (events, item = clips[0]) =>
  decode({ events }, name => {
    assert.equal(name, 'Public clips');
    return { item };
  }).json;
const event = result => 'event: complete\ndata: ' + JSON.stringify([result, 'display text']) + '\n\n';
const wait = { action: 'wait', p_finished: 0.186, threshold: 0.5 };

test('only public clips go to the turn endpoint on a manual run', () => {
  assert.equal(flow.active, false);
  assert.deepEqual(clips.map(item => item.json.audio), ['a', 'b'].map(
    id => 'https://qwenaudio.github.io/qwen-audio-jev/turn-completion/' + id + '.wav'));
  assert.equal(flow.nodes.filter(n => n.type.endsWith('.manualTrigger')).length, 1);
  const url = 'https://funaudiollm-qwen-audio-jev.hf.space/gradio_api/call/turn_completion';
  const [submit, result] = flow.nodes.filter(n => n.type.endsWith('.httpRequest'));
  assert.equal(submit.parameters.url, url);
  assert.equal(submit.parameters.method, 'POST');
  assert.equal(result.parameters.url, '=' + url + '/{{ encodeURIComponent($json.event_id) }}');
  for (const request of [submit, result]) {
    assert.equal(request.parameters.options.redirect.redirect.followRedirects, false);
  }
  assert.equal(result.parameters.options.response.response.responseFormat, 'text');
  for (const n of flow.nodes) {
    assert.equal(n.credentials, undefined);
    assert.ok(!n.continueOnFail && !n.onError && !n.retryOnFail);
  }
});

test('labels stay paired through heartbeats and the threshold belongs to reply', () => {
  const a = read('event: heartbeat\ndata: null\n\n' + event(wait));
  assert.equal(a.clip, 'A');
  assert.equal(a.action, 'wait');
  assert.equal(a.p_finished, wait.p_finished);
  const b = read(event({ ...wait, action: 'reply', p_finished: 0.5 }).replace(/\n/g, '\r\n'), clips[1]);
  assert.equal(b.clip, 'B');
  assert.equal(b.action, 'reply');
  const [rule] = node('Reply now?').parameters.conditions.conditions;
  assert.equal(rule.leftValue, '={{ $json.action }}');
  assert.equal(rule.operator.operation, 'equals');
  assert.equal(rule.rightValue, 'reply');
  assert.deepEqual(flow.connections['Reply now?'].main.map(branch => branch[0].node), ['Reply', 'Keep listening']);
});

test('missing, ambiguous, failed or inconsistent decisions stop the workflow', () => {
  assert.throws(() => read(event(wait), { json: {} }));
  for (const invalid of [
    '', 'event: heartbeat\ndata: null\n\n', 'event: complete\ndata: null\n\n',
    'event: error\ndata: null\n\n' + event(wait), event(wait) + event(wait),
    'event: complete\ndata: broken\n\n', event({}), event({ ...wait, p_finished: -1 }),
    event({ ...wait, action: 'reply', p_finished: 1.1 }), event({ ...wait, p_finished: '0.1' }),
    event({ ...wait, action: 'reply' }), event({ ...wait, threshold: null }),
    event({ ...wait, action: 'maybe' }),
  ]) assert.throws(() => read(invalid));
});
