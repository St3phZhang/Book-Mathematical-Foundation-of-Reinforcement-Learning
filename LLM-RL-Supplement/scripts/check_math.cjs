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
  text = text.replace(/^[ \t]*(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]*\1[ \t]*$/gm, '');
  const snippets = [];
  text = text.replace(/\$\$([\s\S]*?)\$\$/g, (_, tex) => {
    snippets.push({ tex, display: true });
    return '';
  });
  text = text.replace(/`[^`\n]*`/g, '');
  for (const match of text.matchAll(/(?<![\\$])\$([^$\n]+?)(?<!\\)\$(?!\$)/g)) {
    snippets.push({ tex: match[1], display: false });
  }
  for (const snippet of snippets) {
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
                 files, snippets: files.reduce((s, f) => s + f.display + f.inline, 0),
                 errors, passed: errors.length === 0 };
const output = value('--output');
if (output) {
  fs.mkdirSync(path.dirname(path.resolve(output)), { recursive: true });
  fs.writeFileSync(output, JSON.stringify(report, null, 2) + '\n');
}
console.log(JSON.stringify(report, null, 2));
if (errors.length) process.exitCode = 1;
