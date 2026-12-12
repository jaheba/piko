// Vite resolves imports outside its dev server root through the module graph.
import '../../docs/assets/layout.css'
import '../../docs/assets/appearance.js'
import mark from '../../docs/assets/mark.svg'
import './main.js'

document.querySelector('link[rel="icon"]').href = mark
document.querySelector('#docs-link').href = 'https://jaheba.github.io/piko/api/'
