import { defineConfig, type HeadConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin.ts'
import { juliaReplTransformer } from './julia-repl-transformer.ts'
import { repositoryFiles } from './repository-files.ts'
import path from 'path'

const mathjax = mathjaxPlugin()
await mathjax.init

const baseTemp = {
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
}

// Empty for standalone builds; deployment writes the shared list at this URL.
const versionsJs = 'REPLACE_ME_DOCUMENTER_VITEPRESS_VERSIONS_JS'
const versionsHead: HeadConfig[] = versionsJs ? [['script', { src: versionsJs }]] : []

// A local build is rooted at "/". The site is read through a path prefix of
// the KB proxy, which `docs/serve` passes as DOCS_BASE.
const base = process.env.DOCS_BASE ?? baseTemp.base
if (!base.startsWith('/') || !base.endsWith('/')) {
  throw new Error('DOCS_BASE must start and end with /')
}

const navTemp = {
  nav: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}

const nav = navTemp.nav

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base,
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  lastUpdated: true,
  cleanUrls: true,
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // This is required for MarkdownVitepress to work correctly...
  head: [
    // The repository is private and the site is read through the KB only.
    ['meta', { name: 'robots', content: 'noindex,nofollow' }],
    ...versionsHead,
    ['script', { src: `${base}siteinfo.js` }],
    // REPLACE_ME_DOCUMENTER_VITEPRESS_NOINDEX
  ],

  markdown: {
    // Preserve Documenter's explicit, case-sensitive heading and citation anchors.
    anchor: { slugify: (anchor) => anchor },
    component: { inlineTags: ['CitationPreview'] },
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin);
      mathjax.markdownConfig(md);
      repositoryFiles(md, base, path.join(import.meta.dirname, '..', 'public'));
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
  },
  vite: {
    plugins: [
      mathjax.vitePlugin,
    ],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname, '../components')
      }
    },

  },
  themeConfig: {
    outline: 'deep',
    logo: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: {
      provider: 'local',
      options: {
        detailedView: true
      }
    },
    nav,
    sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    editLink: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    socialLinks: [
      { icon: 'github', link: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }
    ],
    footer: {
      message: 'Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>',
      copyright: `© Copyright ${new Date().getUTCFullYear()}.`
    }
  }
})
