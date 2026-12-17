// Catalogue questions and topic alerts run entirely in the browser.
// No question, search history, receipt or email is saved to browser storage.
(() => {
    'use strict';
    const $ = name => document.getElementById('feedback-' + name);
    const make = (tag, text, cls) => {
        const node = document.createElement(tag);
        if (text) node.textContent = text;
        if (cls) node.className = cls;
        return node;
    };
    const storageKey = 'survey4gwml.reader.v1';
    const control = (text, click) => {
        const button = make('button',text);
        button.type = 'button';
        button.onclick = click;
        return button;
    };
    function paperLink(row) {
        const link = make('a',row.title);
        const url = new URL(location.pathname,location.origin);
        url.searchParams.set('paper',row.entry_id);
        link.href = url.href;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        return link;
    }

    function questions({rows,version,show,correct}, entries) {
        const chat = $('chat'), examples = $('examples'), input = $('question');
        const prompt = $('ask').querySelector('.feedback-prompt');
        $('open-ask').hidden = !window.SurveyAnswers?.create;
        if ($('open-ask').hidden) return;
        let ask;
        $('snapshot').textContent = rows.length.toLocaleString('en-US') + ' works · Snapshot ' + version;
        $('open-ask').onclick = () => {
            show('ask');
            input.focus({preventScroll:true});
            if (chat.lastChild) chat.lastChild.scrollIntoView({block:'start'});
        };
        $('clear').onclick = () => {
            chat.replaceChildren();
            input.value = '';
            $('clear').hidden = true;
            prompt.hidden = examples.hidden = false;
            input.focus();
        };
        function answer(question) {
            if (!question.trim()) { input.focus(); return; }
            let result;
            try {
                ask ||= window.SurveyAnswers.create(rows);
                result = ask(question.trim());
                if (result.sources.some(s => !entries.has(s.id))) throw new Error();
            } catch {
                result = {sources:[],text:'The catalogue could not answer this question. Try the main search.'};
            }
            $('clear').hidden = false;
            prompt.hidden = examples.hidden = true;
            const exchange = make('div','','reader-exchange');
            const query = make('p',question,'reader-question');
            query.dir = 'auto';
            const reply = make('p',result.text,'reader-answer');
            reply.dir = 'auto';
            exchange.append(query,reply);
            if (result.sources.length) {
                const sources = make('ol','','reader-sources');
                for (const source of result.sources) {
                    const row = entries.get(source.id);
                    const item = make('li');
                    const extra = make('details');
                    const summary = make('summary',source.basis || 'View source');
                    extra.append(summary,make('p',source.excerpt),
                        control('Report a correction',() => correct(row)));
                    if (result.kind === 'paper') extra.open = true;
                    item.append(paperLink(row));
                    if (row.first_publication?.date && result.kind !== 'paper') {
                        item.append(make('small',row.first_publication.date,'reader-date'));
                    }
                    item.append(extra);
                    sources.append(item);
                }
                exchange.append(sources);
            }
            chat.append(exchange);
            while (chat.childElementCount > 6) chat.firstChild.remove();
            input.value = '';
            input.focus({preventScroll:true});
            exchange.scrollIntoView({block:'start'});
        }
        for (const button of examples.querySelectorAll('button')) button.onclick = () => answer(button.textContent);
        $('query').onsubmit = event => { event.preventDefault(); answer(input.value); };
    }

    function alerts({version,show}, entries) {
        const form = $('follow'), fields = form.querySelector('fieldset');
        const result = $('follow-result'), error = $('follow-error');
        const choices = Array.from($('topics').querySelectorAll('input'));
        const offered = new Set(choices.map(c => c.value));
        const unread = $('unread'), works = $('new-works');
        let saving = false, indexPromise;
        function notice(text) {
            error.textContent = text;
            error.hidden = !text;
            if (text && !$('alerts').hidden) error.scrollIntoView({block:'nearest'});
        }
        function done(text) {
            form.hidden = true;
            $('manage').hidden = false;
            result.textContent = text;
            if (!$('alerts').hidden) result.focus();
        }
        async function index() {
            const hash = document.querySelector('meta[name="reader-index"]').content;
            if (!/^[a-f0-9]{64}$/.test(hash)) throw new Error();
            const r = await fetch('data/reader-index.json?v=' + hash,{credentials:'omit',redirect:'error',referrerPolicy:'no-referrer'});
            if (!r.ok) throw new Error();
            const bytes = await r.arrayBuffer();
            const actual = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
                b => b.toString(16).padStart(2,'0')).join('');
            if (actual !== hash) throw new Error();
            const data = JSON.parse(new TextDecoder().decode(bytes));
            if (data.version !== version || data.schema !== 1 || data.papers.length !== entries.size ||
                data.papers.some(p => !entries.has(p.id))) throw new Error();
            return data.papers;
        }
        function snapshot() {
            indexPromise ||= index().catch(err => { indexPromise = undefined; throw err; });
            return indexPromise;
        }
        const identity = p => [p.id,...p.aliases];
        function badge(count) {
            unread.hidden = !count;
            unread.textContent = count ? String(count) : '';
            $('open-alerts').lastChild.textContent = count ? 'New papers (' + count + ')' : 'Paper alerts';
        }
        function save(state) { localStorage.setItem(storageKey,JSON.stringify(state)); }
        function display(state) {
            $('forget').hidden = false;
            for (const c of choices) c.checked = state.topics.includes(c.value);
            works.replaceChildren();
            const current = state.pending.filter(id => entries.has(id));
            works.hidden = !current.length;
            badge(current.length);
            if (!current.length) return;
            const list = make('ol','','reader-sources');
            for (const id of current) {
                const item = make('li');
                item.append(paperLink(entries.get(id)));
                list.append(item);
            }
            works.append(make('strong','New matches since your last visit'),list,control('Mark all as read',() => {
                try {
                    // Another tab may have removed or changed these topics.
                    if (localStorage.getItem(storageKey) !== JSON.stringify(state)) {
                        notice('Saved topics changed in another tab. Reload to see your current topics.');
                        return;
                    }
                    const next = {...state,pending:[]};
                    save(next);
                    display(next);
                } catch { notice('This browser could not update saved topics.'); }
            }));
        }
        let generation = 0;
        async function refresh() {
            const run = ++generation;
            try {
                const saved = localStorage.getItem(storageKey);
                if (!saved) return;
                $('forget').hidden = false;
                const state = JSON.parse(saved);
                if (!state.topics.length || !state.topics.every(t => offered.has(t))) throw new Error();
                const rows = await snapshot();
                if (generation !== run || saved !== localStorage.getItem(storageKey)) return;
                const seen = new Set(state.seen), pending = new Set(state.pending);
                for (const p of rows) {
                    const keys = identity(p);
                    if (!keys.some(k => seen.has(k)) && p.topics.some(t => state.topics.includes(t))) pending.add(p.id);
                    keys.forEach(k => seen.add(k));
                }
                const next = {topics:state.topics,seen:[...seen],pending:[...pending].filter(id => entries.has(id))};
                save(next);
                display(next);
            } catch { notice('Could not refresh browser alerts. Reload or check local storage.'); }
        }
        refresh();
        $('forget').onclick = () => {
            try {
                generation++;
                localStorage.removeItem(storageKey);
                works.replaceChildren();
                works.hidden = $('forget').hidden = $('manage').hidden = true;
                badge(0);
                form.hidden = false;
                form.reset();
                result.textContent = 'Saved topics and alerts removed from this browser.';
                notice('');
            } catch { notice('Could not remove saved topics. Check browser storage.'); }
        };
        $('open-alerts').onclick = () => show('alerts');
        $('manage').onclick = () => {
            form.hidden = false;
            result.textContent = '';
            $('manage').hidden = true;
            choices[0]?.focus();
        };
        form.onchange = () => {
            notice('');
            result.textContent = '';
        };
        form.onsubmit = async event => {
            event.preventDefault();
            if (saving) return;
            notice('');
            const topics = choices.filter(c => c.checked).map(c => c.value);
            if (!topics.length) { notice('Select at least one topic.'); choices[0].focus(); return; }
            saving = fields.disabled = true;
            try {
                const run = ++generation;
                const previous = localStorage.getItem(storageKey);
                const rows = await snapshot();
                if (generation !== run) return;
                if (previous !== localStorage.getItem(storageKey)) {
                    notice('Saved topics changed in another tab. Reload to see your current topics.');
                    return;
                }
                const next = {topics,seen:[...new Set(rows.flatMap(identity))],pending:[]};
                save(next);
                display(next);
                done('Saved in this browser. Return here to see new matching papers.');
            } catch {
                notice('Could not save. Reload the catalogue and allow browser storage.');
            } finally {
                saving = fields.disabled = false;
            }
        };
    }

    const intro = connected => connected ? 'Explore papers, follow topics or send a private message to the team.'
        : 'Explore papers, follow topics here or draft an email to the team.';

    window.SurveyReader = {attach(options) {
        const entries = new Map(options.rows.map(row => [row.entry_id,row]));
        questions(options,entries);
        alerts(options,entries);
        $('reader').hidden = false;
        $('intro').textContent = intro(options.connected);
        for (const button of document.querySelectorAll('[data-reader-home]')) button.onclick = () => options.show('home');
    }};
})();
