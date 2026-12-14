#!/usr/bin/env node
/* Compile canonical Markdown math with KaTeX; this is a syntax check. */
const fs = require('fs');
const path = require('path');
const args = process.argv.slice(2);
const value = name => {
  const i = args.indexOf(name);
  return i < 0 ? null : args[i + 1];
};
const katex = require(value('--katex-module') || 'katex');
const language = value('--language') || 'en';
if (!['en', 'cn'].includes(language)) throw new Error('--language must be en or cn');
const edition = path.resolve(__dirname, '..', language);
const paths = [path.join(edition, 'README.md')];
for (const folder of ['chapters', 'appendices']) {
  for (const name of fs.readdirSync(path.join(edition, folder)).sort()) {
    if (name.endsWith('.md')) paths.push(path.join(edition, folder, name));
  }
}
const files = [];
const errors = [];
for (const file of paths) {
  let text = fs.readFileSync(file, 'utf8');
  const snippets = [];
  if (/^[ \t]+```math\b/m.test(text)) {
    errors.push({ file: path.relative(edition, file),
                  error: 'GitHub compatibility: keep math fences outside indented list items; nested fences were shown as code in the live renderer.' });
  }
  // Preserve math-fence contents before removing ordinary fenced code.
  // One pass also keeps example math fences inside a larger code fence inert.
  text = text.replace(/^[ \t]*(`{3,}|~{3,})([^\n]*)\n([\s\S]*?)^[ \t]*\1[ \t]*$/gm,
    (_, _fence, info, tex) => {
      if (info.trim() === 'math') snippets.push({ tex, display: true });
      return '';
    });
  text = text.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => {
    snippets.push({ tex, display: true });
    return '';
  });
  // GitHub's $`...`$ form protects inline TeX from Markdown emphasis.
  // Extract it before removing ordinary inline code, or it would be skipped.
  text = text.replace(/\$`([^`]+)`\$/g, (_, tex) => {
    snippets.push({ tex, display: false });
    return '';
  });
  text = text.replace(/`[^`\n]*`/g, '');
  for (const match of text.matchAll(/(?<![\\$])\$([^$\n]+?)(?<!\\)\$(?!\$)/g)) {
    snippets.push({ tex: match[1], display: false });
  }
  for (const snippet of snippets) {
    // Observed on GitHub's live renderer on 2026-12-14. KaTeX accepts this
    // macro, so compilation alone would miss the published-page failure.
    if (/\\operatorname\b/.test(snippet.tex)) {
      errors.push({ file: path.relative(edition, file), expression: snippet.tex,
                    error: 'GitHub compatibility: \\operatorname was rejected by the live renderer; use an equivalent supported form.' });
    }
    if (snippet.tex.includes('<')) {
      errors.push({ file: path.relative(edition, file), expression: snippet.tex,
                    error: 'GitHub compatibility: use \\lt in TeX; raw < caused malformed expressions in the live renderer.' });
    }
    try {
      katex.renderToString(snippet.tex, {
        displayMode: snippet.display, throwOnError: true, strict: 'ignore', trust: false,
      });
    } catch (error) {
      errors.push({ file: path.relative(edition, file), expression: snippet.tex, error: String(error) });
    }
  }
  files.push({ file: path.relative(edition, file),
               display: snippets.filter(x => x.display).length,
               inline: snippets.filter(x => !x.display).length });
}
const report = { tool: 'KaTeX', version: katex.version,
                 language, scope: 'Canonical chapters, appendices, and contents; no duplicated BOOK.md',
                 github_compatibility: 'Checks observed operatorname, raw-less-than and nested-fence failures; parses protected inline math. Live rendering still requires separate verification.',
                 files, snippets: files.reduce((s, f) => s + f.display + f.inline, 0),
                 errors, passed: errors.length === 0 };
const output = value('--output');
if (output) {
  fs.mkdirSync(path.dirname(path.resolve(output)), { recursive: true });
  fs.writeFileSync(output, JSON.stringify(report, null, 2) + '\n');
}
console.log(JSON.stringify(report, null, 2));
if (errors.length) process.exitCode = 1;
