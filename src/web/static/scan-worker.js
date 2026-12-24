// trustyfile — reads the 2D-Doc in one image of the live scanner (scan.js),
// away from the page so the camera's image stays smooth.
//
// ZXing (WebAssembly) runs on the visitor's device: the image never leaves it.
'use strict';

importScripts('zxing-wasm-3.1.9/reader.js');

// Our own copy of the file: by default the library fetches it from a CDN.
ZXingWASM.prepareZXingModule({overrides: {locateFile: (file) => 'zxing-wasm-3.1.9/' + file}});

self.onmessage = async function (event) {
    const {image, shrink} = event.data;
    try {
        const found = await ZXingWASM.readBarcodes(image, {
            formats: ['DataMatrix'], tryInvert: false, tryDownscale: shrink,
        });
        // "DC" opens every 2D-Doc; another DataMatrix (a parcel label) is not ours.
        const code = found.find((one) => one.text.startsWith('DC'));
        const at = code && code.position;
        self.postMessage({code: code ? {
            // The bytes, not the text: ZXing writes the separators as "<GS>" in it,
            // which breaks the signature.
            bytes: code.bytes,
            corners: [at.topLeft, at.topRight, at.bottomRight, at.bottomLeft].map(({x, y}) => [x, y]),
        } : null});
    } catch (error) {
        self.postMessage({failed: true});   // the WebAssembly file did not load, or is not supported
    }
};
