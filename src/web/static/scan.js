// trustyfile — the live 2D-Doc scanner of the landing page.
//
// The "Scan a 2D-Doc" button opens the camera in the page. Its images are read
// here, one after the other (scan-worker.js), and never sent. Once a code is
// read, its content goes to POST /scan, which checks the signature; the blue
// frame moves around the code and takes the colour of the verdict, then the
// results page opens. A browser without camera access keeps what app.js does
// with the button: take a photo.
(function () {
    'use strict';

    const dialog = document.getElementById('tf-cam');
    const media = navigator.mediaDevices;
    if (!dialog || !dialog.showModal || !media || !media.getUserMedia) return;

    const WORKER = document.currentScript.src.replace('scan.js', 'scan-worker.js');   // keeps ?v=
    // Every other image is read inside the frame, where a small code is enlarged
    // up to twice; the others on the whole screen, shrunk: quick, for a larger code
    // held anywhere. Sizes chosen on simulated camera images (issue #298).
    const FRAME = 0.66;           // side of the resting frame, of the short side of the screen
    const FRAME_MARGIN = 1.06;    // read a little outside of it
    const FRAME_PIXELS = 1500;    // side of the image read, in pixels
    const SCREEN_PIXELS = 1600;   // longest side of the image read, in pixels
    // A phone does not focus closer than about 20 cm, too far for a small code: with
    // this zoom it is read from there.
    const ZOOM = 2;
    const HINT_AFTER_MS = 6000;   // nothing read yet: say how to hold the phone
    const STOP_AFTER_MS = 60000;  // a scanner left open must not send for ever
    const MOVE_MS = 520;          // the frame travels to the code
    const FOUND_MS = 400;         // it stays blue around it
    const VERDICT_MS = 1300;      // the verdict stays readable before the page changes

    const video = dialog.querySelector('video');
    const still = dialog.querySelector('.tf-cam-still');   // the image being read, in full
    const cut = document.createElement('canvas');          // the part of it that is read
    const status = dialog.querySelector('.tf-cam-status');
    const paths = {};
    ['shade', 'fill', 'brackets'].forEach(function (name) {
        paths[name] = dialog.querySelector('.tf-cam-' + name);
    });
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)');

    let run = 0;          // changes when the scanner opens or closes: ends the work under way
    let stream = null;
    let worker = null;
    let lost = false;     // the worker failed: it will not answer any more
    let reply = null;     // ends the wait for the worker's answer
    let frame = resting;  // gives the four corners of the frame, in pixels of the dialog

    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

    function show(state, text) {
        dialog.dataset.state = state;
        if (status.textContent !== text) status.textContent = text;
    }

    // ---- Geometry ----------------------------------------------------------
    // The video covers the dialog (object-fit: cover): enlarged, centred, its
    // edges cut off. `scale` is that enlargement.
    function view() {
        const width = dialog.clientWidth, height = dialog.clientHeight;
        const vw = still.width, vh = still.height;
        return {width, height, vw, vh, scale: Math.max(width / vw, height / vh)};
    }

    const along = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];

    function resting() {
        const width = dialog.clientWidth, height = dialog.clientHeight;
        const half = Math.min(width, height) * FRAME / 2, x = width / 2, y = height / 2;
        return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half]];
    }

    // The corners of the code (pixels of the video), a little outside of it.
    function around(corners) {
        const v = view();
        const quad = corners.map(([x, y]) => [
            v.width / 2 + (x - v.vw / 2) * v.scale,
            v.height / 2 + (y - v.vh / 2) * v.scale,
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
    // Listened to from the start: a file that does not load fails while the
    // visitor is still allowing the camera, and says so only once.
    function startWorker() {
        worker = new Worker(WORKER);
        lost = false;
        reply = null;
        worker.onmessage = (event) => reply(event.data);
        worker.onerror = () => {
            lost = true;
            if (reply) reply({failed: true});
        };
    }

    function ask(message) {
        return new Promise(function (resolve) {
            if (lost) return resolve({failed: true});
            reply = resolve;
            worker.postMessage(message, [message.image.data.buffer]);
        });
    }

    // The code in the camera's image of this moment: {code} or {failed}.
    async function read(wholeScreen) {
        still.width = video.videoWidth;
        still.height = video.videoHeight;
        still.getContext('2d').drawImage(video, 0, 0);
        const v = view();
        let width = v.width / v.scale, height = v.height / v.scale;   // what the visitor sees
        if (!wholeScreen) width = height = Math.min(width, height) * FRAME * FRAME_MARGIN;
        const zoom = wholeScreen ? Math.min(1, SCREEN_PIXELS / Math.max(width, height))
            : Math.min(2, FRAME_PIXELS / width);
        const left = (v.vw - width) / 2, top = (v.vh - height) / 2;
        cut.width = Math.round(width * zoom);
        cut.height = Math.round(height * zoom);
        const context = cut.getContext('2d');
        context.imageSmoothingQuality = 'high';
        context.drawImage(still, left, top, width, height, 0, 0, cut.width, cut.height);
        const answer = await ask({image: context.getImageData(0, 0, cut.width, cut.height), shrink: wholeScreen});
        if (answer.code) answer.code.corners = upright(answer.code.corners.map(([x, y]) => [left + x / zoom, top + y / zoom]));
        return answer;
    }

    // The same corners, from the top left one on screen: the frame does not spin around a turned code.
    function upright(corners) {
        const sums = corners.map(([x, y]) => x + y);
        const first = sums.indexOf(Math.min(...sums));
        return corners.map((_, i) => corners[(first + i) % 4]);
    }

    // The verdict on a code, or null when it takes another reading.
    async function check(code, again) {
        try {
            const lang = document.documentElement.lang;
            const response = await fetch(`/scan?lang=${lang}&again=${Number(again)}`, {method: 'POST', body: code.bytes});
            return response.status === 200 ? await response.json() : null;
        } catch (error) {
            return null;   // no network for a moment: the next image tries again
        }
    }

    async function look(id) {
        const started = performance.now();
        let last = '';   // what was read before: the same twice is a sure reading
        for (let wholeScreen = true; id === run; wholeScreen = !wholeScreen) {
            const {code, failed} = await read(wholeScreen);
            if (id !== run) return;
            if (failed) return fail(dialog.dataset.nothing);
            if (code) {
                const content = code.bytes.join();
                const answer = await check(code, content === last);
                if (id !== run) return;
                if (answer) return found(answer, code.corners, id);
                last = content;
            }
            const elapsed = performance.now() - started;
            if (elapsed > STOP_AFTER_MS) return fail(dialog.dataset.nothing);
            if (elapsed > HINT_AFTER_MS) show('looking', dialog.dataset.hold);
            await new Promise(requestAnimationFrame);
        }
    }

    async function found(answer, corners, id) {
        still.hidden = false;   // the image that was read, so the frame fits it exactly
        stopCamera();
        show('found', dialog.dataset.found);
        await moveTo(() => around(corners), id);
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

    // Not every browser lets a page zoom: the scanner then works without.
    function zoomIn(track) {
        const range = track.getCapabilities && track.getCapabilities().zoom;
        if (range) track.applyConstraints({advanced: [{zoom: Math.min(ZOOM, range.max)}]}).catch(() => {});
    }

    async function open() {
        const id = ++run;
        startWorker();   // loads while the visitor allows the camera
        frame = resting;
        still.hidden = true;
        show('looking', dialog.dataset.aim);
        dialog.showModal();
        draw(frame());
        try {
            // As many pixels as the camera has: the code is read from further away.
            const camera = await media.getUserMedia({
                video: {facingMode: 'environment', width: {ideal: 3840}, height: {ideal: 2160}},
            });
            if (id !== run) return camera.getTracks().forEach((track) => track.stop());
            stream = camera;
            video.srcObject = camera;
            zoomIn(camera.getVideoTracks()[0]);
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
        worker.terminate();   // or its late answer would reach the next opening
    });
    document.addEventListener('visibilitychange', function () {
        if (document.hidden) dialog.close();
    });
    window.addEventListener('resize', function () {
        if (dialog.open) draw(frame());
    });
})();
