# Champion Helper staging website

Static site deployed through Cloudflare Workers Static Assets. No application data or metadata is served by this project. The staging site is informational; the release ZIP is not published until clean-machine checks and redistribution review pass.

From `server/helper-site`, run `npm ci` and `npm run dev` to preview locally. Run `npm run deploy` to publish the staging version to `pokemonchamp-helper-site-staging.aaronzengsd.workers.dev`. Update the dated release status as gates change. The production site should use a separate Worker and a reviewed versioned ZIP with checksum.
