/* Survey4GWML figure exports. The on-screen chart and its data are never resized. */
(() => {
    'use strict';
    const SOURCE_URL = 'https://iphysresearch.github.io/Survey4GWML/';
    const PDF_URL = new URL('vendor/jspdf-4.2.1.umd.min.js', document.currentScript.src).href;
    const WIDTH = 1280, PADDING = 48, CHART_WIDTH = WIDTH - 2 * PADDING, CHART_HEIGHT = 640, SCALE = 3;
    let charts = {}, statistics = {}, pdfLoading;
    // Export titles stand alone when a figure is shared outside this website.
    const FIGURES = {
        taskTrendChart: ['Machine-Learning Tasks in Gravitational-Wave Research', 'Annual indexed papers by task'],
        objectTrendChart: ['Research Objects in Gravitational-Wave Machine Learning', 'Annual indexed papers by research object'],
        modelTrendChart: ['Model Families in Gravitational-Wave Machine Learning', 'Annual indexed papers by model label'],
        detectorTrendChart: ['Gravitational-Wave Machine Learning across Detector Groups', 'Annual indexed papers: LVK, PTA, CE/ET, LISA, Taiji and TianQin'],
        yearChart: ['Growth of the Gravitational-Wave Machine-Learning Literature', 'Annual number of unique indexed papers'],
        taskChart: ['Most Common Tasks in Gravitational-Wave Machine Learning', 'Up to ten most frequent task labels'],
        objectChart: ['Research Objects in the Gravitational-Wave ML Index', 'Up to ten most frequent research-object labels'],
        modelChart: ['Model Labels in the Gravitational-Wave ML Index', 'Up to ten most frequent model labels; use and discussion may overlap'],
        detectorChart: ['Detector Coverage of the Gravitational-Wave ML Index', 'Up to ten most frequent detector labels'],
        signalChart: ['Signal Types in the Gravitational-Wave ML Index', 'Up to ten most frequent signal labels'],
        authorChart: ['Authors in the Gravitational-Wave Machine-Learning Index', 'Up to twenty authors by indexed paper count']
    };

    function pdfLibrary() {
        if (window.jspdf?.jsPDF) return Promise.resolve(window.jspdf.jsPDF);
        if (!pdfLoading) {
            pdfLoading = new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = PDF_URL;
                script.onload = () => window.jspdf?.jsPDF ? resolve(window.jspdf.jsPDF) : reject(new Error('PDF library unavailable'));
                script.onerror = () => { script.remove(); reject(new Error('Could not load PDF export. Please retry.')); };
                document.head.append(script);
            }).catch(error => { pdfLoading = null; throw error; });
        }
        return pdfLoading;
    }

    function textLines(context, text, width) {
        const lines = []; let line = '';
        for (const word of text.split(/\s+/)) {
            const next = line ? line + ' ' + word : word;
            if (line && context.measureText(next).width > width) { lines.push(line); line = word; }
            else line = next;
        }
        if (line) lines.push(line);
        return lines;
    }

    function metadata(id) {
        const chart = charts[id];
        if (!chart) throw new Error('This chart has not finished loading.');
        const box = chart.canvas.closest('.chart-box');
        const [title, subtitle] = FIGURES[id] || [box.querySelector('h3').textContent, 'Survey4GWML literature index'];
        const date = statistics.generated_at.slice(0, 10);
        const years = Object.keys(statistics.by_year || statistics.years || {}).filter(y => /^\d{4}$/.test(y)).map(Number).sort((a, b) => a - b);
        const range = years.length ? `${years[0]}-${years[years.length - 1]}` : 'all recorded years';
        const annual = id.endsWith('TrendChart') || id === 'yearChart';
        const note = `${subtitle}. ${annual ? `First-publication year, ${range}, including preprints.` : `Index coverage: ${range}.`}`;
        const visible = chart.data.datasets.filter((_, i) => chart.isDatasetVisible(i)).length;
        const view = visible === chart.data.datasets.length ? 'View: all displayed series.' : `View: ${visible} of ${chart.data.datasets.length} series visible, matching the selected legend.`;
        return {chart, title, note, date, view,
            source: `Source: Survey4GWML. Snapshot ${date}; ${statistics.total_papers} unique indexed papers.`,
            counting: id === 'yearChart' ? 'One count per unique indexed paper in its first-publication year.' : id === 'detectorTrendChart' ? 'One count per unique paper and detector group; groups overlap. CE/ET is a union. Scope includes studies, simulations and substantive discussion.' : id === 'authorChart' ? 'One count per credited author and unique paper; names may be ambiguous. Counts are not a quality ranking.' : 'One count per unique paper and label; labels overlap. Scope includes studies, simulations and substantive discussion.',
            timing: `First public date includes preprints; the snapshot year is year-to-date. Index SHA-256: ${(statistics.papers_sha256 || '').slice(0, 16)}.`,
            filename: 'survey4gwml-' + title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') + '-' + date};
    }

    function renderChart(meta) {
        const horizontal = meta.chart.options.indexAxis === 'y';
        const chartHeight = horizontal ? Math.max(CHART_HEIGHT,
            meta.chart.data.labels.reduce((sum, label) => sum + Math.max(34, (Array.isArray(label) ? label.length : 1) * 22 + 12), 72)) : CHART_HEIGHT;
        const host = document.createElement('div');
        host.style.cssText = `position:fixed;left:-100000px;top:0;width:${CHART_WIDTH}px;height:${chartHeight}px;visibility:hidden;pointer-events:none`;
        const canvas = document.createElement('canvas'); canvas.width = CHART_WIDTH; canvas.height = chartHeight;
        host.append(canvas); document.body.append(host);
        let copy;
        try {
            const annual = meta.chart.config.type === 'line' || meta.chart.canvas.id === 'yearChart';
            copy = new Chart(canvas, {
                type: meta.chart.config.type,
                data: {
                    labels: [...meta.chart.data.labels],
                    datasets: meta.chart.data.datasets.map((dataset, i) => ({
                        ...dataset, data: [...dataset.data], hidden: !meta.chart.isDatasetVisible(i),
                        borderWidth: dataset.borderWidth || 2, pointRadius: meta.chart.config.type === 'line' ? 3 : undefined
                    }))
                },
                options: {
                    responsive: false, maintainAspectRatio: false, animation: false, devicePixelRatio: SCALE,
                    indexAxis: horizontal ? 'y' : 'x', font: {family: 'Arial, sans-serif', size: 18},
                    plugins: {
                        legend: {display: meta.chart.options.plugins.legend.display, position: 'bottom', labels: {font: {size: 18}, padding: 16, boxWidth: 28}},
                        tooltip: {enabled: false}
                    },
                    scales: {
                        x: {beginAtZero: true, grid: {display: false}, ticks: {font: {size: 18}, precision: 0, maxRotation: 45}, title: {display: annual || horizontal, text: annual ? 'First-publication year' : 'Papers', font: {size: 18}}},
                        y: {beginAtZero: true, grid: {color: '#eeeeee'}, ticks: {font: {size: 18}, precision: 0, autoSkip: !horizontal}, title: {display: !horizontal, text: 'Papers', font: {size: 18}}}
                    }
                }
            });
            // Flatten transparency against white for consistent printing and PDF viewers.
            const opaque = document.createElement('canvas'); opaque.width = canvas.width; opaque.height = canvas.height;
            const context = opaque.getContext('2d'); context.fillStyle = '#ffffff'; context.fillRect(0, 0, opaque.width, opaque.height); context.drawImage(canvas, 0, 0);
            return {canvas: opaque, dispose: () => { copy.destroy(); host.remove(); }};
        } catch (error) { copy?.destroy(); host.remove(); throw error; }
    }

    function crc32(bytes) {
        let crc = 0xffffffff;
        for (const byte of bytes) { crc ^= byte; for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0); }
        return (crc ^ 0xffffffff) >>> 0;
    }

    function pngChunk(name, data) {
        const bytes = new Uint8Array(data.length + 12); const view = new DataView(bytes.buffer);
        view.setUint32(0, data.length);
        bytes.set([...name].map(c => c.charCodeAt(0)), 4); bytes.set(data, 8);
        view.setUint32(bytes.length - 4, crc32(bytes.subarray(4, bytes.length - 4)));
        return bytes;
    }

    async function taggedPng(blob, meta) {
        const bytes = new Uint8Array(await blob.arrayBuffer()); const parts = [bytes.slice(0, 8)];
        const density = new Uint8Array(9); const view = new DataView(density.buffer);
        view.setUint32(0, 11811); view.setUint32(4, 11811); density[8] = 1; // 300 dpi in pixels/metre.
        for (let offset = 8; offset < bytes.length;) {
            const length = new DataView(bytes.buffer, offset, 4).getUint32(0);
            const name = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
            if (name !== 'pHYs') parts.push(bytes.slice(offset, offset + length + 12));
            if (name === 'IHDR') {
                parts.push(pngChunk('pHYs', density));
                for (const [key, value] of Object.entries({Title: meta.title, Source: SOURCE_URL, Description: `${meta.note} ${meta.source} ${meta.counting} ${meta.timing} ${meta.view}`})) {
                    parts.push(pngChunk('tEXt', Uint8Array.from(key + '\0' + value, character => character.charCodeAt(0) <= 255 ? character.charCodeAt(0) : 45)));
                }
            }
            offset += length + 12;
        }
        return new Blob(parts, {type: 'image/png'});
    }

    async function pngFigure(meta, image) {
        const canvas = document.createElement('canvas'); const context = canvas.getContext('2d');
        context.font = 'bold 28px Arial'; const title = textLines(context, meta.title, CHART_WIDTH);
        context.font = '17px Arial'; const note = textLines(context, meta.note, CHART_WIDTH);
        const chartTop = 78 + title.length * 36 + note.length * 24;
        const chartHeight = image.height / SCALE;
        const footerTop = chartTop + chartHeight + 26;
        context.font = '16px Arial';
        const footer = [meta.source, meta.counting, meta.timing, meta.view, SOURCE_URL].flatMap(line => textLines(context, line, CHART_WIDTH));
        const height = footerTop + footer.length * 24 + 28;
        canvas.width = WIDTH * SCALE; canvas.height = height * SCALE;
        context.scale(SCALE, SCALE); context.fillStyle = '#ffffff'; context.fillRect(0, 0, WIDTH, height);
        context.fillStyle = '#555555'; context.font = '16px Arial'; context.fillText('Survey4GWML', PADDING, 34);
        context.fillStyle = '#222222'; context.font = 'bold 28px Arial';
        title.forEach((line, i) => context.fillText(line, PADDING, 76 + i * 36));
        context.font = '17px Arial'; context.fillStyle = '#555555';
        note.forEach((line, i) => context.fillText(line, PADDING, 76 + title.length * 36 + i * 24));
        context.drawImage(image, PADDING, chartTop, CHART_WIDTH, chartHeight);
        context.font = '16px Arial';
        footer.forEach((line, i) => context.fillText(line, PADDING, footerTop + i * 24));
        const blob = await new Promise((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error('PNG export failed')), 'image/png'));
        return taggedPng(blob, meta);
    }

    async function pdfFigure(meta, image) {
        const jsPDF = await pdfLibrary();
        const pdf = new jsPDF({orientation: 'landscape', unit: 'mm', format: 'a4', compress: true});
        pdf.setDocumentProperties({title: meta.title, author: 'Survey4GWML', subject: `${meta.source} ${meta.counting}`, keywords: 'gravitational waves, machine learning, literature statistics', creator: 'Survey4GWML chart export'});
        pdf.setFont('helvetica', 'normal'); pdf.setFontSize(9); pdf.setTextColor(85); pdf.text('Survey4GWML', 14, 9);
        pdf.setFont('helvetica', 'bold'); pdf.setFontSize(16); pdf.setTextColor(34);
        const titleLines = pdf.splitTextToSize(meta.title, 269);
        pdf.text(titleLines, 14, 18);
        const noteTop = 20 + titleLines.length * 6;
        pdf.setFont('helvetica', 'normal'); pdf.setFontSize(9); pdf.setTextColor(85);
        const noteLines = pdf.splitTextToSize(meta.note, 269);
        if (noteLines.length) pdf.text(noteLines, 14, noteTop);
        const imageTop = noteTop + noteLines.length * 4 + 3;
        const footer = [meta.source, meta.counting, meta.timing, meta.view].flatMap(line => pdf.splitTextToSize(line, 269));
        const footerTop = 198 - footer.length * 4;
        const imageHeight = Math.min(footerTop - imageTop - 5, 269 * image.height / image.width);
        const imageWidth = imageHeight * image.width / image.height;
        pdf.addImage(image.toDataURL('image/png'), 'PNG', (297 - imageWidth) / 2, imageTop, imageWidth, imageHeight, undefined, 'FAST');
        pdf.setFontSize(8.5);
        footer.forEach((line, i) => pdf.text(line, 14, footerTop + i * 4));
        pdf.setTextColor(0, 112, 192); pdf.textWithLink(SOURCE_URL, 14, 200, {url: SOURCE_URL});
        return pdf.output('blob');
    }

    async function build(id, format) {
        if (!['png', 'pdf'].includes(format)) throw new Error('Choose PNG or PDF.');
        if (document.fonts?.ready) await document.fonts.ready;
        const meta = metadata(id); const image = renderChart(meta);
        try {
            const blob = format === 'png' ? await pngFigure(meta, image.canvas) : await pdfFigure(meta, image.canvas);
            return {blob, filename: meta.filename + '.' + format};
        } finally { image.dispose(); }
    }

    async function download(id, format) {
        const toolbar = document.querySelector(`.chart-export-actions[data-chart="${id}"]`);
        if (toolbar?.dataset.busy === 'true') return;
        const status = toolbar?.querySelector('.chart-export-status');
        if (toolbar) { toolbar.dataset.busy = 'true'; toolbar.querySelectorAll('button').forEach(b => { b.disabled = true; }); }
        if (status) status.textContent = `Preparing ${format.toUpperCase()}...`;
        try {
            const file = await build(id, format); const url = URL.createObjectURL(file.blob);
            const link = document.createElement('a'); link.href = url; link.download = file.filename;
            document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 10000);
            if (status) status.textContent = `Downloaded ${format.toUpperCase()}`;
            return file.filename;
        } catch (error) {
            if (status) status.textContent = 'Export failed. Please retry.';
            throw error;
        } finally {
            if (toolbar) { toolbar.dataset.busy = 'false'; toolbar.querySelectorAll('button').forEach(b => { b.disabled = !charts[id]; }); }
        }
    }

    function attach(options) {
        charts = options.charts; statistics = options.statistics;
        document.querySelectorAll('.chart-box .chart-canvas').forEach(canvas => {
            const box = canvas.closest('.chart-box'); if (box.querySelector('.chart-export-actions')) return;
            const heading = box.querySelector('h3'); const row = document.createElement('div'); row.className = 'chart-heading';
            heading.before(row); row.append(heading);
            const toolbar = document.createElement('div'); toolbar.className = 'chart-export-actions'; toolbar.dataset.chart = canvas.id;
            for (const format of ['png', 'pdf']) {
                const button = document.createElement('button'); button.type = 'button'; button.className = 'chart-export-button';
                button.dataset.format = format; button.textContent = format.toUpperCase(); button.disabled = !charts[canvas.id];
                button.setAttribute('aria-label', `Download ${heading.textContent} as ${format.toUpperCase()}`);
                button.title = format === 'png' ? 'Download high-resolution PNG (300 dpi)' : 'Download PDF with source citation';
                button.addEventListener('click', () => { download(canvas.id, format).catch(error => console.error('Chart export:', error)); });
                toolbar.append(button);
            }
            const status = document.createElement('span'); status.className = 'chart-export-status'; status.setAttribute('aria-live', 'polite');
            toolbar.append(status); row.append(toolbar);
        });
    }
    window.SurveyChartExport = {attach, build, download};
})();
