import { readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import type MarkdownIt from 'markdown-it'

// `docs/kernel_pages.jl` writes page content as `generated-markdown` code
// blocks and stages the repository files it links below `public/files/`.
// These rules turn that output into the page:
//
// 1. a `generated-markdown` block is replaced by the Markdown it contains;
// 2. a link to `/files/<repository path>` must name a staged file and becomes
//    a download. VitePress puts the site base before it when it renders the
//    link, as before every link that begins with `/`;
// 3. such a link alone in its paragraph becomes an expandable reader of the
//    complete file. VitePress does not render that link, so the base is put
//    before it here. Several links in one paragraph stay download links.
export function repositoryFiles(md: MarkdownIt, base: string, publicDir: string) {
  md.core.ruler.after('block', 'generated-markdown', state => {
    for (let i = 0; i < state.tokens.length; i++) {
      const token = state.tokens[i]
      if (token.type !== 'fence' || token.info.trim() !== 'generated-markdown') continue
      const tokens: typeof state.tokens = []
      state.md.block.parse(token.content, state.md, state.env, tokens)
      state.tokens.splice(i, 1, ...tokens)
      i += tokens.length - 1
    }
  })

  md.core.ruler.after('inline', 'repository-file-downloads', state => {
    for (const block of state.tokens) {
      for (const link of block.children ?? []) {
        const url = link.attrGet('href')
        if (link.type !== 'link_open' || !url?.startsWith('/files/')) continue
        if (!statSync(path.join(publicDir, url)).isFile()) throw new Error('Missing repository file ' + url)
        link.attrSet('download', path.basename(url))
      }
    }
  })

  md.core.ruler.after('repository-file-downloads', 'repository-file-readers', state => {
    const escape = md.utils.escapeHtml
    for (let i = 0; i + 2 < state.tokens.length; i++) {
      const [open, inline, close] = state.tokens.slice(i, i + 3)
      if (open.type !== 'paragraph_open' || inline.type !== 'inline' || close.type !== 'paragraph_close') continue
      const children = inline.children ?? []
      if (children.length !== 3 || children[0].type !== 'link_open' || children[1].type !== 'text' || children[2].type !== 'link_close') continue
      const relative = (children[0].attrGet('href') ?? '').slice(1)
      if (!/^files\/[\w./-]+\.(jl|py)$/.test(relative)) continue
      const url = base + relative
      const filename = path.basename(relative)
      const source = readFileSync(path.join(publicDir, relative), 'utf8')
      const token = new state.Token('html_block', '', 0)
      token.content = [
        '<details class="kernel-full-source">',
        '<summary>' + escape(children[1].content) + '</summary>',
        '<a href="' + escape(url) + '" download="' + escape(filename) + '">Download ' + escape(filename) + '</a>',
        '<pre tabindex="0" aria-label="' + escape(filename) + '" v-pre><code>' + escape(source) + '</code></pre>',
        '</details>\n'
      ].join('\n')
      state.tokens.splice(i, 3, token)
    }
  })
}
