// Feedback is independent of the catalogue loader. Keep drafts in this page only.
(() => {
    'use strict';
    const byId = name => document.getElementById('feedback-' + name);
    const dialog = byId('dialog');
    if (!dialog?.showModal) return;

    const launcher = byId('launcher');
    const form = byId('form');
    const message = byId('message');
    const email = byId('email');
    const search = byId('search');
    const field = byId('field');
    const submit = byId('submit');
    const status = byId('status');
    const error = byId('error');
    const recipient = byId('contact').textContent.trim();
    const canonical = document.querySelector('link[rel="canonical"]').href;
    const meta = name => document.querySelector('meta[name="feedback-' + name + '"]')?.content.trim();
    const siteKey = meta('turnstile-key');
    const api = feedbackOrigin(meta('api'));
    const topics = {
        correction: ['Report a correction', 'What should we change?', 'Describe the issue and cite a page or source if possible.'],
        suggestion: ['Suggest a paper', 'Which paper should we review?', 'Paste an arXiv ID, DOI or paper link.'],
        publication: ['Update a publication', 'What has changed since the listed version?', 'Add a DOI, journal reference or new version.'],
        other: ['Leave a message', 'What would you like us to know?', 'Tell us about a site issue, question or idea.']
    };
    let papers = [];
    let version = '';
    let kind, paper, duplicate;
    let lastRequest;
    let busy = false;

    // Only a local testing site can use an HTTP or challenge-free local API.
    function feedbackOrigin(value) {
        if (!value || !crypto.randomUUID) return '';
        try {
            const url = new URL(value);
            const local = host => ['localhost', '127.0.0.1', '[::1]'].includes(host);
            if (url.username || url.password || url.search || url.hash || url.pathname !== '/') return '';
            if (local(url.hostname)) return local(location.hostname) && /^https?:$/.test(url.protocol) ? url.origin : '';
            return url.protocol === 'https:' && siteKey ? url.origin : '';
        } catch {
            return '';
        }
    }

    function show(name) {
        for (const section of ['home', 'form', 'draft', 'sent', 'ask', 'alerts']) {
            byId(section).hidden = section !== name;
        }
        status.textContent = '';
        if (!dialog.open) return;
        dialog.querySelector('.feedback-content').scrollTop = 0;
        byId(name).querySelector('.feedback-prompt').focus({preventScroll: true});
    }

    function open() {
        if (!dialog.open) dialog.showModal();
        const prompt = dialog.querySelector('.feedback-content > :not([hidden]) .feedback-prompt');
        if (prompt) prompt.focus({preventScroll: true});
    }

    function notice(text, verification = false) {
        error.hidden = !text;
        error.dataset.verification = String(verification);
        error.textContent = text;
        if (text && dialog.open && !form.hidden) error.scrollIntoView({block: 'nearest'});
    }

    function selectPaper(entry) {
        paper = entry;
        byId('paper').hidden = !paper;
        byId('picker').hidden = !!paper || !['correction', 'publication'].includes(kind);
        if (paper) {
            byId('title').textContent = paper.title;
            byId('ids').textContent = [paper.arxiv_id && 'arXiv ' + paper.arxiv_id, paper.doi]
                .filter(Boolean).join(' · ') || paper.entry_id;
        }
        search.value = '';
        byId('results').replaceChildren();
        notice('');
    }

    function begin(topic, entry, keepText = false) {
        if (busy) return;
        if (!keepText && (topic !== kind || entry !== paper)) {
            if ((message.value.trim() || email.value.trim()) && !confirm('Discard your draft and start a new message?')) return;
            form.reset();
        }
        kind = topic;
        const [title, question, hint] = topics[kind];
        byId('topic').textContent = title;
        byId('prompt').textContent = question;
        byId('message-label').textContent = kind === 'suggestion' ? 'Paper identifier or link' : 'Your message';
        message.placeholder = hint;
        byId('field-label').hidden = kind !== 'correction';
        byId('switch').textContent = topics[kind === 'correction' ? 'publication' : 'correction'][0];
        selectPaper(entry);
        checkSuggestion();
        show('form');
        prepareChallenge();
    }

    // Exact normalized identifiers only, including verified aliases. A match is a
    // suggestion to amend an entry, never grounds for rejecting the visitor's note.
    function identifier(value) {
        const text = String(value || '').trim().toLowerCase()
            .replace(/^https?:\/\/(?:www\.)?arxiv\.org\/(?:abs|pdf)\//, '')
            .replace(/^https?:\/\/(?:dx\.)?doi\.org\//, '').replace(/^(?:arxiv|doi):\s*/, '');
        if (/^10\.\d{4,9}\/\S+$/.test(text)) return text;
        const id = text.replace(/\.pdf$/, '').replace(/v\d+$/, '');
        return /^(?:\d{4}\.\d{4,5}|[a-z.-]+\/\d{7})$/.test(id) ? id : '';
    }

    const identifiers = new Map();
    function checkSuggestion() {
        const note = message.value.trim();
        duplicate = kind === 'suggestion' && identifiers.get(identifier(note));
        byId('duplicate').hidden = !duplicate;
        byId('duplicate').querySelector('p').textContent = duplicate ? 'Already listed: ' + duplicate.title : '';
    }

    function findPaper() {
        const query = search.value.trim().toLowerCase();
        const results = byId('results');
        results.replaceChildren();
        if (!query) return;
        const exact = identifiers.get(identifier(query));
        const matches = exact ? [exact] : papers.filter(row => [row.title, row.arxiv_id, row.entry_id, row.doi]
            .some(value => value && value.toLowerCase().includes(query))).slice(0, 6);
        if (!matches.length) {
            results.textContent = papers.length ? 'No match. Check the identifier or suggest a paper.' : 'The index is unavailable. Try again or leave a message.';
        }
        for (const match of matches) {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = match.title;
            const id = document.createElement('small');
            id.textContent = match.arxiv_id || match.doi || match.entry_id;
            button.append(id);
            button.onclick = () => {
                selectPaper(match);
                (kind === 'correction' ? field : message).focus();
            };
            results.append(button);
        }
    }

    function paperContext() {
        const p = paper;
        const selected = kind === 'publication' ? 'Publication' : field.value;
        const current = {
            'AI-generated summary': p.summary,
            'Classification': JSON.stringify({...p.classification, detector: p.detector, signal_type: p.signal_type}),
            'Why included': p.inclusion_rationale?.explanation,
            'Authors or title': p.title + ' · ' + [p.authors].flat().join(', '),
            'BibTeX or DOI': p.bibtex,
            'Abstract': p.abstract,
            'Publication': [p.publication_status, p.publication_venue, p.doi].filter(Boolean).join(' · ')
        }[selected];
        const url = new URL(canonical);
        url.searchParams.set('paper', p.entry_id);
        const clip = text => text.length > 1000 ? text.slice(0, 999).replace(/[\uD800-\uDBFF]$/, '') + '…' : text;
        return {
            id: p.entry_id, title: clip(p.title), url: url.href, field: selected, version,
            ...(p.arxiv_id && {arxiv: p.arxiv_id}), ...(p.doi && {doi: p.doi}), ...(current && {current: clip(current)})
        };
    }

    function payload() {
        notice('');
        if (['correction', 'publication'].includes(kind) && !paper) {
            notice('Choose a paper from the search results first.');
            search.focus();
            return;
        }
        const note = message.value.trim();
        if (!note) {
            notice('Enter a message before continuing.');
            message.focus();
            return;
        }
        return {kind, message: note, ...(paper && {paper: paperContext()}),
            ...(api && email.value.trim() && {email: email.value.trim()})};
    }

    function prepareDraft() {
        const data = payload();
        if (!data) return;
        const subject = '[Survey4GWML] ' + topics[kind][0];
        const lines = [subject, '', data.message];
        if (data.paper) {
            const p = data.paper;
            lines.push('', p.title, p.url, 'Paper ID: ' + p.id, 'Catalogue version: ' + p.version, 'Field: ' + p.field);
            if (p.arxiv) lines.push('arXiv: ' + p.arxiv);
            if (p.doi) lines.push('DOI: ' + p.doi);
            if (p.current) lines.push('Current entry: ' + p.current);
        }
        const body = lines.join('\r\n');
        const address = 'mailto:' + recipient + '?subject=' + encodeURIComponent(subject);
        const href = address + '&body=' + encodeURIComponent(body);
        byId('address').textContent = recipient;
        byId('body').value = body;
        byId('mailto').href = href.length > 1800 ? address : href;
        byId('long').hidden = href.length <= 1800;
        show('draft');
    }

    let challengeLoader;
    function loadChallenge() {
        if (window.turnstile) return Promise.resolve();
        if (challengeLoader) return challengeLoader;
        challengeLoader = new Promise((resolve, reject) => {
            const script = document.createElement('script');
            script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
            script.onload = resolve;
            script.onerror = () => { challengeLoader = null; script.remove(); reject(); };
            document.head.append(script);
        });
        return challengeLoader;
    }
    let loading, widget, token;
    function prepareChallenge() {
        if (!api || !siteKey || widget !== undefined || loading) return;
        const container = byId('challenge');
        const unavailable = () => {
            token = '';
            container.dataset.failed = 'true';
            notice('Verification is unavailable. Retry or prepare an email instead.', true);
        };
        const render = () => {
            loading = false;
            try {
                widget = window.turnstile.render(container, {
                    sitekey: siteKey, action: 'feedback', size: container.clientWidth < 300 ? 'compact' : 'flexible',
                    callback(value) {
                        token = value;
                        delete container.dataset.failed;
                        if (error.dataset.verification === 'true') notice('');
                    },
                    'expired-callback'() { token = ''; },
                    'error-callback': unavailable
                });
            } catch { unavailable(); }
        };
        loading = true;
        loadChallenge().then(render, () => { loading = false; unavailable(); });
    }

    function resetChallenge() {
        token = '';
        if (widget !== undefined) window.turnstile.reset(widget);
        else prepareChallenge();
    }

    function received(result) {
        if (typeof result?.id !== 'string' || !/^GW-[A-F0-9]{12}$/.test(result.id) ||
            typeof result.token !== 'string' || !/^[a-f0-9]{64}$/.test(result.token)) {
            throw new Error('Missing receipt');
        }
        byId('id').textContent = result.id;
        byId('receipt').href = api + '/receipt#' + result.id + '/' + result.token;
        byId('ack').textContent = kind === 'suggestion' ? 'The team will review your recommendation before making an inclusion decision.' : '';
        byId('last').hidden = false;
        byId('body').value = '';
        byId('mailto').removeAttribute('href');
        form.reset();
        lastRequest = kind = paper = undefined;
        show('sent');
    }

    async function send(data) {
        if (siteKey && !token) {
            if (!loading && byId('challenge').dataset.failed) resetChallenge();
            notice('Complete verification or prepare an email instead.', true);
            return;
        }
        // Use the same request ID if a connection was lost after storage.
        const snapshot = JSON.stringify(data);
        if (snapshot !== lastRequest?.snapshot) lastRequest = {snapshot, id: crypto.randomUUID()};
        busy = true;
        form.querySelector('fieldset').disabled = true;
        submit.textContent = 'Sending…';
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 20000);
        try {
            const response = await fetch(api + '/v1/tickets', {
                method: 'POST', credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
                headers: {'Content-Type': 'application/json'}, signal: controller.signal,
                body: JSON.stringify({...data, requestId: lastRequest.id, website: byId('website').value, turnstileToken: token})
            });
            const result = await response.json();
            if (response.ok) return received(result);
            const details = {
                rate_limited: 'Too many requests. Wait before retrying or use email.',
                validation: 'Check your message and email address, then try again.',
                verification_failed: 'Verification failed. Complete the check again or use email.',
                too_large: 'The message is too long. Shorten it or use email.'
            };
            notice(details[result.error] || 'Could not send your message. Retry or prepare an email instead.');
        } catch {
            notice('No receipt was confirmed. Retry the same message or use email.');
        } finally {
            clearTimeout(timeout);
            busy = false;
            form.querySelector('fieldset').disabled = false;
            submit.textContent = 'Send feedback';
            if (siteKey) resetChallenge();
        }
    }

    async function copy(text, control) {
        try {
            await navigator.clipboard.writeText(text);
            status.textContent = 'Copied.';
        } catch {
            control.focus();
            if (control.select) control.select();
            status.textContent = control.select ? 'Copy the selected message manually.' : 'Use the link menu to copy the private address.';
        }
    }

    byId('intro').textContent = api ? 'Send a private message, with or without your email.' : 'Prepare an email with us, then send it from your inbox.';
    byId('privacy').textContent = api
        ? 'Check replies using your private link. Only the team sees your contact email. No automatic emails are sent. Please avoid sensitive details.'
        : 'Send the draft from your email account. This page does not send messages automatically.';
    byId('email-label').hidden = !api;
    byId('fallback').hidden = !api;
    submit.textContent = api ? 'Send feedback' : 'Prepare email';
    submit.disabled = false;
    form.onsubmit = event => {
        event.preventDefault();
        if (busy) return;
        if (!api) return prepareDraft();
        const data = payload();
        if (data) send(data);
    };
    dialog.querySelectorAll('[data-feedback-kind]').forEach(button => {
        button.onclick = () => begin(button.dataset.feedbackKind);
    });
    launcher.onclick = open;
    byId('close').onclick = () => dialog.close();
    byId('back').onclick = () => {
        byId('resume').hidden = !(message.value.trim() || email.value.trim());
        show('home');
    };
    byId('resume').onclick = byId('edit').onclick = () => show('form');
    byId('new').onclick = () => { byId('resume').hidden = true; show('home'); };
    byId('last').onclick = () => show('sent');
    byId('change').onclick = () => { selectPaper(); search.focus(); };
    byId('switch').onclick = () => begin(kind === 'correction' ? 'publication' : 'correction', paper, true);
    byId('update').onclick = () => begin('publication', duplicate, true);
    byId('correct').onclick = () => begin('correction', duplicate, true);
    byId('copy').onclick = () => copy(byId('body').value, byId('body'));
    byId('copy-link').onclick = () => copy(byId('receipt').href, byId('receipt'));
    byId('fallback').onclick = prepareDraft;
    search.oninput = findPaper;
    message.oninput = checkSuggestion;
    document.addEventListener('click', event => {
        const source = event.target.closest('[data-feedback-paper]');
        if (!source) return;
        const match = papers.find(p => p.entry_id === source.dataset.feedbackPaper);
        if (match) {
            open();
            begin('correction', match);
        }
    });

    // Only accept the main page's validated catalogue, never fetch a separate copy.
    window.SurveyFeedback = {
        attach(rows, dataVersion) {
            papers = rows;
            version = dataVersion;
            identifiers.clear();
            for (const row of papers) {
                const keys = [row.arxiv_id, row.doi, row.entry_id, ...(row.aliases || [])];
                for (const alias of row.bibliographic_aliases || []) {
                    if (alias.identity_verified === true) keys.push(alias.arxiv_id, alias.doi);
                }
                for (const key of keys) {
                    const normalized = identifier(key);
                    if (normalized) identifiers.set(normalized, row);
                }
            }
            document.body.classList.add('feedback-ready');
            if (search.value) findPaper();
            checkSuggestion();
            window.SurveyReader?.attach({rows, version, connected: Boolean(api), show,
                correct: entry => begin('correction', entry)});
        }
    };
    launcher.hidden = false;
})();
