// Query the same validated public projection as the paper list. No network or storage.
(() => {
    'use strict';

    const lower = value => String(value || '').normalize('NFKC').trim().toLowerCase();
    const words = value => lower(value).match(/[\p{Script=Han}]|[\p{Script=Latin}\d]+/gu) || [];
    const phrase = value => words(value).join(' ');
    const year = row => String(row.first_publication?.date || row.year || '').slice(0, 4);
    const date = row => row.first_publication?.date || year(row);
    const clip = text => text.length <= 220 ? text : Array.from(text).slice(0, 216).join('') + '…';
    const arxiv = /\b(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[a-z-]+)?\/\d{7})(?:v\d+)?\b/gi;
    const doi = /\b10\.\d{4,9}\/[-._;()/:a-z0-9+%]+/gi;
    const key = value => lower(value).replace(/^arxiv:\s*/, '').replace(/v\d+$/, '');
    const facets = {
        task: p => p.classification?.task_types,
        object: p => p.classification?.research_objects,
        method: p => p.classification?.inference_methods || p.inference_methods,
        signal: p => p.signal_type,
        detector: p => p.detector,
        model: p => p.classification?.model_types,
        role: p => p.document_role ? [p.document_role] : []
    };
    // Short forms refer to one named catalogue facet. They do not imply actual use.
    const terms = {
        'task:parameter_estimation': 'parameter estimation|参数估计|参数推断',
        'task:detection': 'detection|探测|检测',
        'task:denoising': 'denoising|去噪|降噪',
        'task:waveform_modeling': 'waveform modeling|waveform modelling|波形建模',
        'task:anomaly_detection': 'anomaly detection|异常检测',
        'task:glitch_classification': 'glitch classification|毛刺分类',
        'task:population_inference': 'population inference|群体推断',
        'task:sky_localization': 'sky localization|天空定位',
        'object:neutron_stars': 'neutron stars|neutron star|中子星',
        'model:agent': 'agent|agents|智能体',
        'model:deep_learning': 'deep learning|深度学习',
        'signal:bbh': 'bbh|bbhs|binary black hole|binary black holes|双黑洞',
        'signal:bns': 'bns|binary neutron star|binary neutron stars|双中子星',
        'signal:nsbh': 'nsbh|neutron star black hole|中子星黑洞',
        'signal:cbc': 'cbc|compact binary coalescence|致密双星并合',
        'signal:emri': 'emri|emris|extreme mass ratio inspirals|极端质量比旋近|极端质量比螺旋',
        'signal:glitch': 'glitch|glitches|毛刺',
        'signal:cw': 'cw|continuous waves|continuous gravitational waves|连续引力波',
        'signal:stochastic': 'sgwb|stochastic background|stochastic gravitational wave background|随机引力波背景',
        'detector:lisa': 'lisa|激光干涉空间天线',
        'detector:taiji': 'taiji|太极|太极计划',
        'detector:tianqin': 'tianqin|天琴|天琴计划',
        'detector:pta': 'pta|pulsar timing arrays|pulsar timing array|脉冲星计时阵列',
        'detector:einstein_telescope': 'et|einstein telescope|爱因斯坦望远镜',
        'detector:cosmic_explorer': 'ce|cosmic explorer',
        'model:cnn': 'cnn|cnns|convolutional neural network|convolutional neural networks|卷积神经网络',
        'model:neural_network': 'neural networks|neural network|神经网络',
        'model:normalizing_flow': 'normalizing flows|normalizing flow|归一化流|正规化流',
        'model:transformer': 'transformers|transformer',
        'model:llm': 'llm|llms|large language model|large language models|大语言模型',
        'model:diffusion': 'diffusion models|diffusion model|扩散模型',
        'model:gaussian_process': 'gaussian processes|gaussian process|高斯过程',
        'model:random_forest': 'random forests|random forest|随机森林',
        'model:svm': 'svm|support vector machines|支持向量机',
        'method:sbi': 'sbi|simulation based inference|基于模拟的推断',
        'role:review': 'review|reviews|综述',
        'role:white_paper': 'white paper|white papers|白皮书',
        'role:primary_research': 'primary research|原创研究',
        'use:actual_use': 'actually use|use|uses|used|using|apply|applied|employ|employed|实际使用|使用|采用|运用|应用',
        'use:discussion': 'discuss|discussing|discussed|discussion|讨论',
        'use:baseline': 'baseline|baselines|基线'
    };

    function proof(row, model, role) {
        const card = row.model_usage?.find(m => m.model_type === model &&
            m.evidence_status === 'source_reviewed' && m.usage_roles?.includes(role));
        return card?.evidence?.find(e => e.usage_role === role && e.quote && e.source?.asset_id &&
            e.source.source_version_id && Number.isInteger(e.pdf_page) && e.pdf_page > 0);
    }

    function create(rows) {
        const papers = new Map(), ids = new Map(), titles = new Map(), dictionary = new Map();
        function index(map, label, row) {
            if (!label) return;
            // A collision should not silently pick whichever paper happened to come last.
            map.set(label, map.has(label) && map.get(label) !== row ? null : row);
        }
        for (const row of rows) {
            if (!row.entry_id || !row.title || papers.has(row.entry_id)) continue;
            papers.set(row.entry_id, row);
            index(titles, lower(row.title), row);
            for (const id of [row.entry_id, ...(row.aliases || [])]) {
                index(ids, lower(id), row);
                if (/^arxiv:/i.test(id)) index(ids, key(id), row);
                if (/^doi:/i.test(id)) index(ids, lower(id).slice(4), row);
            }
            for (const item of [row, ...(row.bibliographic_aliases || []).filter(a => a.identity_verified === true)]) {
                index(ids, key(item.arxiv_id), row);
                index(ids, lower(item.doi), row);
            }
            for (const [facet, get] of Object.entries(facets)) {
                for (const label of get(row) || []) dictionary.set(phrase(label), facet + ':' + label);
            }
        }
        // Treat the domain itself as context, even when a legacy record registered it as a narrow label.
        for (const name of ['gw','gravitational wave','gravitational waves']) dictionary.delete(name);
        for (const [filter, aliases] of Object.entries(terms)) {
            for (const name of aliases.split('|')) dictionary.set(phrase(name), filter);
        }
        const list = [...papers.values()].sort((a,b) => date(b).localeCompare(date(a)) || a.entry_id.localeCompare(b.entry_id));
        const longest = Math.max(...Array.from(dictionary.keys(), name => name.split(' ').length));
        const lookupWords = new Set(words('arxiv doi pdf cite reference paper show find look up summary summarise summarize describe what is this about the me of explain why was included your index catalogue in tell article abstract title please can you give a 简述介绍请帮我简单总结概述这篇文章论文献的摘要为什么被收录了说什么讲内容是主要哪查找一下'));
        const skip = new Set(words('a an all any and are were articles article about by can catalogue could do does data find for from give have in index involve involving is list me model models of on paper papers please related research show studies study survey task tell the there that to topic what which with works work you tagged labeled gravitational waves wave gw gwml ai ml machine learning 引力波有哪些几篇论文文章文献工作请给我列出相关的包括了进行关于中上与和为个年模型方法研究在'));
        return function ask(query) {
            const raw = lower(query);
            const zh = /[\p{Script=Han}]/u.test(raw);
            const lang = (en, cn) => zh ? cn : en;
            const unknown = () => ({kind:'unknown', total:0, sources:[], text:lang(
                'I could not verify that from this catalogue. Try a paper title, arXiv ID, DOI or a topic such as “Latest LISA papers”.',
                '当前目录无法核实这个问题。请提供论文题名、arXiv 编号、DOI，或试试“最新的 LISA 论文”。')});
            if (!raw || raw.length > 400 || !list.length) return unknown();

            const source = (p, evidence) => {
                if (evidence) return {
                    id:p.entry_id, excerpt:clip(evidence.quote),
                    basis:clip(evidence.source.source_version_id) + ' · ' + lang('PDF p. ', 'PDF 第 ') +
                        evidence.pdf_page + (zh ? ' 页' : '')
                };
                const [basis, text] = p.summary ? [lang('AI-generated summary','AI 生成摘要'), p.summary]
                    : p.abstract ? [lang('Abstract','摘要'), p.abstract] : [lang('Title','题名'), p.title];
                return {id:p.entry_id, excerpt:clip(text), basis};
            };
            function paper(p, why = false) {
                if (!p) return unknown();
                const rationale = p.inclusion_rationale;
                const ref = source(p);
                if (why) {
                    if (!rationale?.explanation || rationale.status === 'pending_review') return unknown();
                    ref.excerpt = clip(rationale.explanation);
                    ref.basis = lang('Why included','收录依据') + (rationale.evidence_basis ? ' · ' + rationale.evidence_basis : '');
                }
                const when = date(p) ? lang('First public date ', '首次公开日期 ') + date(p) : '';
                const role = p.document_role?.replaceAll('_',' ');
                const text = [role,when,p.doi && 'DOI ' + p.doi].filter(Boolean).join(' · ');
                return {kind:'paper', total:1, text:text || lang('Catalogue record', '目录记录'), sources:[ref]};
            }
            if (titles.has(raw) || ids.has(raw)) return paper(titles.has(raw) ? titles.get(raw) : ids.get(raw));
            if (/\b(?:best|better|worst|prove[sd]?|compare|versus|vs|outperform\w*|accuracy|faster|independent|safe|without|not|exclude|or|most|highest|lowest|why(?!.*includ)|how (?!many)|what is (?:a|an))\b|最好|最佳|最优|性能|证明|比较|对比|独立|排除|不含|或者|如何|为什么(?!.*收录)/u.test(raw)) return unknown();

            const dois = raw.match(doi) || [];
            const arxivs = raw.replace(doi,' ').match(arxiv) || [];
            if (dois.length || arxivs.length || /\b(?:arxiv|doi)\b|\b10\.\d+\//.test(raw)) {
                if (dois.length + arxivs.length !== 1) return unknown();
                const request = raw.replace(doi,' ').replace(arxiv,' ').replace(/https?:\/\/(?:www\.|dx\.)?(?:doi\.org\/|arxiv\.org\/(?:abs|pdf)\/)/g,' ');
                if (words(request).some(word => !lookupWords.has(word))) return unknown();
                const id = dois.length ? dois[0].replace(/[.;,]+$/,'') : key(arxivs[0]);
                const answer = paper(ids.get(id), /includ|收录/.test(request));
                if (answer.total && /v\d+$/i.test(arxivs[0])) {
                    answer.text += lang(' · Work-level record, version not checked.', ' · 仅按作品匹配，未核对指定版本。');
                }
                return answer;
            }
            const count = /\b(?:how many|count|number of|total)\b|多少|几篇|数量|总数/.test(raw);
            const latest = /\b(?:latest|recent|newest|new)\b|最新|最近|近期/.test(raw);
            let rest = raw.replace(/\b(?:how many|count|number of|total|latest|recent|newest|new)\b|多少|几篇|数量|总数|最新|最近|近期/g,' ');
            const years = rest.match(/\b(?:19|20)\d{2}\b/g) || [];
            if (years.length > 1) return unknown();
            const since = /\bsince\b|以来/.test(rest);
            rest = rest.replace(/\bfirst (?:published|public|publication)\b|首次公开|首次发表/g,' ').replace(/\b(?:19|20)\d{2}\b|\bsince\b|以来/g,' ');
            const tokens = words(rest), filters = new Set(), keywords = [];
            for (let i=0; i<tokens.length;) {
                let length = Math.min(longest,tokens.length-i), match;
                for (;length>0;length--) {
                    match = dictionary.get(tokens.slice(i,i+length).join(' '));
                    if (match) break;
                }
                if (match) {
                    filters.add(match);
                    i += length;
                } else {
                    if (!skip.has(tokens[i])) keywords.push(tokens[i]);
                    i++;
                }
            }
            const criteria = Array.from(filters, filter => filter.split(':'));
            const uses = criteria.filter(([k]) => k === 'use').map(([,v]) => v);
            const models = criteria.filter(([k]) => k === 'model').map(([,v]) => v);
            const role = uses[0];
            const model = models[0];
            if (uses.length > 1 || (role && models.length !== 1) || (since && !years.length)) return unknown();
            const scope = criteria.filter(([k]) => k !== 'use');
            if (!scope.length && !keywords.length && !years.length && !latest &&
                !(count && /paper|work|studies|articles|catalogue|论文|文献/.test(raw))) return unknown();
            // Do not silently ignore an unrecognized constraint. Residual terms must occur
            // as whole words in the paper title or author list.
            if (keywords.some(word => word.length < 2)) return unknown();
            const found = list.filter(p => {
                if (years.length && (since ? year(p) < years[0] : year(p) !== years[0])) return false;
                if (!scope.every(([field,label]) => facets[field](p)?.includes(label))) return false;
                if (role && !proof(p,model,role)) return false;
                if (!keywords.length) return true;
                const fields = new Set(words([p.title,...(p.author_names || p.authors || [])].join(' ')));
                return keywords.every(term => fields.has(term));
            });
            if (!found.length) return unknown();
            if (!count && !latest && keywords.length && found.length === 1 && !scope.length) return paper(found[0]);
            const names = zh ? {role:'文献类型',task:'任务',method:'推断方法',model:'模型',detector:'探测器',object:'研究对象',signal:'信号'} : {};
            const display = label => /^(?:cnn|lisa|bbh|bns|emri|pta|ligo|lvk|llm|cbc|svm|sbi|nsbh|cw|kagra)$/.test(label)
                ? label.toUpperCase() : label.replaceAll('_',' ');
            const conditions = scope.map(([field,label]) => display(label) +
                (zh ? '（' + names[field] + '）' : ' (' + field + ')'));
            if (role) conditions.push((zh ? {actual_use:'原文核实有实际使用',discussion:'原文核实有讨论',baseline:'原文核实作为基线'} : {actual_use:'actual use verified',discussion:'discussion verified',baseline:'baseline verified'})[role]);
            if (keywords.length) conditions.push(keywords.join(' ') + lang(' (title or author)','（题名或作者）'));
            if (years.length) conditions.push((since ? lang('first public since ','首次公开自 ') : lang('first public in ','首次公开于 ')) + years[0]);
            const n = found.length;
            let text = lang(n + (n === 1 ? ' indexed work' : ' indexed works'), '目录中共 ' + n + ' 篇');
            if (conditions.length) text += lang(' matching ', '符合 ') + conditions.join(zh ? '、' : ', ');
            text += lang('.','。');
            if (model && !role) text += lang(' A model tag alone does not establish use.', '模型标签不能单独证明实际使用。');
            if (scope.some(([k]) => k === 'detector')) text += lang(' Detector scope includes simulations and discussion.', '探测器范围含模拟与讨论。');
            if (latest || n > 4) text += lang(' Latest by first public date, including preprints.', '按首次公开日期列出最近的作品，含预印本。');
            return {kind:count ? 'count' : 'list', total:n, text, sources:found.slice(0,4).map(p => source(p,role && proof(p,model,role)))};
        };
    }

    globalThis.SurveyAnswers = Object.freeze({create});
})();
