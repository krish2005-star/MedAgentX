import {defineConfig} from 'vite'

const portalTarget=process.env.MEDAGENTX_PORTAL_PROXY??'http://127.0.0.1:8000'
const proxy={'/api/v1/portal':{target:portalTarget}}
const research=process.env.MEDAGENTX_RESEARCH_UI==='1'
export default defineConfig({
  plugins:research?[]:[{
    name:'hide-research-entry',
    configureServer(server){
      server.middlewares.use((req,res,next)=>{
        if(req.url?.split('?')[0]==='/research.html'){
          res.statusCode=404
          res.end()
        }else next()
      })
    },
  }],
  server:{proxy},
  preview:{proxy},
  build:{rollupOptions:{input:research?{portal:'index.html',research:'research.html'}:'index.html'}},
})
