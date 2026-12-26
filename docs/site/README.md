# Launch page preview

This static page is a review surface, not the live dinkster.org website. It has
no deployment configuration, account service, analytics or remote-access setup.
The install section and root README both point to `docs/install.md`; the
download uses the same `docs/first-workflow.json` as that guide.

Serve the repository's docs directory locally, without a build or dependencies:

```sh
python3 -m http.server 29436 --bind 127.0.0.1 --directory docs
```

Open `http://127.0.0.1:29436/site/`. Keep the parent docs directory when copying
the preview so the starter download continues to work. The page also opens as
a local file. Copy buttons fall back to selecting text if clipboard access is
unavailable. External GitHub links require internet access.

The preview's GitHub install-guide links use this review branch so readers see
the matching native-tools instructions before landing. Retarget them to the
chosen maintained branch before publishing the website or deleting this branch.

The public domain currently serves a Squarespace Coming Soon page. No dedicated
website repository was found among the owner's repositories. The existing
Frontend `packages/site` builds account, authorization and Desktop surfaces;
this preview does not replace those surfaces or enter the application build.
Domain administration and the eventual deployment destination need an owner
decision. Do not enable Pages or repoint DNS as part of reviewing this source.

## Image and font sources

`composition-editor.png` is an unretouched capture of Dusk ridges running in the
installed browser editor. `composition-detail.png` crops that capture for narrow
screens. `editor-detail.png` crops the separate four-node starter run.
`dusk-ridges.png` is the finished output of two Composite Images nodes and Save
Image on three original procedural PNG layers. These CPU runs used public engine
0.0.23.dev1862, editor 0.1.1.dev2899 and image pack 0.0.43. They are not captures
of the latest channel, and they do not prove that a new installation works.
The artwork and starter workflow are dedicated to the public domain under CC0.

Noto Sans and Noto Sans Mono, their SIL Open Font License (`assets/LICENSE`), and
the Dinkster SVG branding are copied from Dinkster-Frontend. The branding retains
its existing project ownership. This page is a standalone design reference;
integration into the product site must use the shared component and stylesheet
rules rather than importing this preview's inline styles into the app.

## Installation scope

The Python package downloads the channel-selected native tools. Those tools
installed engine 0.0.23.dev51300315434 and editor 0.1.1.dev2975 on X570 Linux CPU.
The starter passed CLI check/run and editor file-drop, Run, Save and Library
reopen/run. Every saved output pixel matched an independent expected composite.
Use the native tools for setup and management; the older `dinkster setup` parser
in public CLI 0.0.23 cannot read the current Nightly frontend selection.

The walkthrough requires `unzip` and the Linux system CA bundle at
`/etc/ssl/certs/ca-certificates.crt`. Other platforms were not exercised.
Desktop downloads remain held. No packaging changes belong in this preview.
