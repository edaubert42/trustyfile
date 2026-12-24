// trustyfile — the live 2D-Doc scanner of the landing page.
//
// The "Scan a 2D-Doc" button opens the camera in the page. The middle of the
// image goes to POST /scan, one image after the other. Once a code is read, the
// blue frame moves around it and takes the colour of the verdict, then the
// results page opens. A browser without camera access keeps what app.js does
// with the button: take a photo.
(function () {
    'use strict';

    const dialog = document.getElementById('tf-cam');
    const media = navigator.mediaDevices;
    if (!dialog || !dialog.showModal || !media || !media.getUserMedia) return;

    const IMAGE_SIDE = 1600;      // longest side sent, in pixels: about 300 KB
    const PAUSE_MS = 250;         // between an answer and the next image
    const HINT_AFTER_MS = 6000;   // nothing read yet: say how to hold the phone
    const STOP_AFTER_MS = 60000;  // a scanner left open must not send for ever
    const MOVE_MS = 520;          // the frame travels to the code
    const FOUND_MS = 400;         // it stays blue around it
    const VERDICT_MS = 1300;      // the verdict stays readable before the page changes

    const video = dialog.querySelector('video');
    const still = dialog.querySelector('.tf-cam-still');   // the image being read, in full
    const cut = document.createElement('canvas');          // its middle, which is sent
    const status = dialog.querySelector('.tf-cam-status');
    const paths = {};
    ['shade', 'fill', 'brackets'].forEach(function (name) {
        paths[name] = dialog.querySelector('.tf-cam-' + name);
    });
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)');

    let run = 0;          // changes when the scanner opens or closes: ends the work under way
    let stream = null;
    let frame = resting;  // gives the four corners of the frame, in pixels of the dialog

    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

    function show(state, text) {
        dialog.dataset.state = state;
        if (status.textContent !== text) status.textContent = text;
    }

    // ---- Geometry ----------------------------------------------------------
    // The video covers the dialog (object-fit: cover): enlarged, centred, its
    // edges cut off. `scale` is that enlargement; `side` is the middle square
    // the visitor sees, in pixels of the video.
    function view() {
        const width = dialog.clientWidth, height = dialog.clientHeight;
        const vw = still.width, vh = still.height;
        const scale = Math.max(width / vw, height / vh);
        return {width, height, vw, vh, scale, side: Math.min(width, height) / scale};
    }

    const along = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

    function resting() {
        const width = dialog.clientWidth, height = dialog.clientHeight;
        const half = Math.min(width, height) * 0.33, x = width / 2, y = height / 2;
        return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]];
    }

    // The corners the server found (fractions of the image sent), a little outside the code.
    function around(corners) {
        const v = view();
        const quad = corners.map(([x, y]) => [
            v.width / 2 + (x - 0.5) * v.side * v.scale,
            v.height / 2 + (y - 0.5) * v.side * v.scale,
        ]);
        const centre = along(along(quad[0], quad[2], 0.5), along(quad[1], quad[3], 0.5), 0.5);
        return quad.map((corner) => along(centre, corner, 1.18));
    }

    function draw(quad) {
        const bend = (corner, i) => {
            const before = quad[(i + 3) % 4], after = quad[(i + 1) % 4];
            return {
                arm: along(corner, before, 0.26), start: along(corner, before, 0.1), corner,
                end: along(corner, after, 0.1), tip: along(corner, after, 0.26),
            };
        };
        const bends = quad.map(bend);
        const outline = bends.map((b, i) => `${i ? 'L' : 'M'}${b.start}Q${b.corner} ${b.end}`).join('') + 'Z';
        paths.brackets.setAttribute('d', bends.map((b) => `M${b.arm}L${b.start}Q${b.corner} ${b.end}L${b.tip}`).join(''));
        paths.fill.setAttribute('d', outline);
        paths.shade.setAttribute('d', `M0,0H${dialog.clientWidth}V${dialog.clientHeight}H0Z${outline}`);
    }

    function moveTo(target, id) {
        const from = frame();
        frame = target;
        if (calm.matches) { draw(target()); return Promise.resolve(); }
        const started = performance.now();
        return new Promise(function (resolve) {
            requestAnimationFrame(function step(now) {
                if (id !== run) return resolve();
                const left = 1 - Math.min(1, Math.max(0, now - started) / MOVE_MS);
                // Goes slightly past the code, then settles on it.
                const t = 1 - 2.4 * left ** 3 + 1.4 * left ** 2;
                draw(target().map((corner, i) => along(from[i], corner, t)));
                if (left > 0) requestAnimationFrame(step); else resolve();
            });
        });
    }

    // ---- Reading -----------------------------------------------------------
    async function read() {
        still.width = video.videoWidth;
        still.height = video.videoHeight;
        still.getContext('2d').drawImage(video, 0, 0);
        const v = view();
        cut.width = cut.height = Math.round(Math.min(IMAGE_SIDE, v.side));
        const context = cut.getContext('2d');
        context.imageSmoothingQuality = 'high';
        context.drawImage(still, (v.vw - v.side) / 2, (v.vh - v.side) / 2, v.side, v.side, 0, 0, cut.width, cut.height);
        const image = await new Promise((resolve) => cut.toBlob(resolve, 'image/jpeg', 0.75));
        try {
            const body = new FormData();
            body.append('files', image, 'scan.jpg');
            body.append('lang', document.documentElement.lang);
            const response = await fetch('/scan', {method: 'POST', body});
            return response.status === 200 ? await response.json() : null;
        } catch (error) {
            return null;   // no network, or no image, for a moment: the next one tries again
        }
    }

    async function look(id) {
        const started = performance.now();
        while (id === run) {
            const answer = await read();
            if (id !== run) return;
            if (answer) return found(answer, id);
            const elapsed = performance.now() - started;
            if (elapsed > STOP_AFTER_MS) return fail(dialog.dataset.nothing);
            if (elapsed > HINT_AFTER_MS) show('looking', dialog.dataset.closer);
            await wait(PAUSE_MS);
        }
    }

    async function found(answer, id) {
        still.hidden = false;   // the image that was read, so the frame fits it exactly
        stopCamera();
        show('found', dialog.dataset.found);
        await moveTo(() => around(answer.corners), id);
        await wait(FOUND_MS);
        if (id !== run) return;
        show(answer.level, answer.title);
        await wait(VERDICT_MS);
        if (id === run) window.location.assign(answer.url);
    }

    function fail(message) {
        stopCamera();
        show('failed', message);
    }

    // ---- Camera ------------------------------------------------------------
    function stopCamera() {
        if (stream) stream.getTracks().forEach((track) => track.stop());
        stream = null;
    }

    async function open() {
        const id = ++run;
        frame = resting;
        still.hidden = true;
        show('looking', dialog.dataset.aim);
        dialog.showModal();
        draw(frame());
        try {
            // As many pixels as the camera has: some phones only focus from 20 cm away.
            const camera = await media.getUserMedia({
                video: {facingMode: 'environment', width: {ideal: 3840}, height: {ideal: 2160}},
            });
            if (id !== run) return camera.getTracks().forEach((track) => track.stop());
            stream = camera;
            video.srcObject = camera;
            await video.play();
        } catch (error) {
            if (id === run) fail(dialog.dataset.refused);
            return;
        }
        look(id);
    }

    document.querySelector('.tf-dz-scan').addEventListener('click', function (event) {
        event.stopPropagation();   // app.js would open the photo input
        open();
    });
    dialog.querySelector('.tf-cam-close').addEventListener('click', () => dialog.close());
    dialog.querySelector('.tf-cam-photo').addEventListener('click', function () {
        dialog.close();
        document.getElementById('tf-scan').click();
    });
    dialog.addEventListener('close', function () {
        run += 1;
        stopCamera();
    });
    document.addEventListener('visibilitychange', function () {
        if (document.hidden) dialog.close();
    });
    window.addEventListener('resize', function () {
        if (dialog.open) draw(frame());
    });
})();
