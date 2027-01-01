// A local, nonpersistent WebKit playback check. No network or microphone.
import WebKit
import AppKit
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
final class ScreenCheck: NSObject, WKNavigationDelegate {
    let exercise = """
    const v=document.getElementById('player')
    const buttons=document.getElementById('shots').children
    const expect=(x,why)=>{if(!x)throw new Error(why)}
    const ready=(evt)=>new Promise((ok,no)=>{
      const fail=()=>no(new Error('media '+v.currentSrc))
      v.addEventListener('error',fail,{once:true})
      v.addEventListener(evt,()=>{v.removeEventListener('error',fail);ok()},{once:true})
    })
    expect(buttons.length===16,'buttons')
    v.muted=true;v.preload="auto"
    const rows=[]
    const times=[6,3,20,13.5,9,10.5,4.5,13.5,4.5,9,22,6,9,9,4.5,7]
    for (const i of [0,2,4,5,9,10,12,13,11,15,14,8,6,7,1,3]) {
      const loaded=ready('loadedmetadata')
      buttons[i].click()
      await loaded
      expect(Math.abs(v.duration-times[i])<.003,'duration '+i)
      if(v.readyState<2)await ready('loadeddata')
      if(v.seeking)await ready('seeked')
      if(i===0){
        const p=ready('seeked')
        document.getElementById('cues').children[1].click()
        await p
        expect(Math.floor(v.currentTime*36)===62,'cue')
        const next=ready('seeked')
        document.getElementById('next').click()
        await next
        expect(Math.floor(v.currentTime*36)===63,'step')
      }
      if(i===2)expect(Math.floor(v.currentTime*8)===32,'new paired frame')
      if(i===5)expect(Math.floor(v.currentTime*8)===29,'paired frame')
      if(i===9)expect(Math.floor(v.currentTime*24)===72,'restored frame')
      rows.push([i,v.videoWidth,v.videoHeight,v.duration])
      if(i===0||i===1){
        const start=ready('seeked')
        v.currentTime=.001
        await start
        const ended=ready('ended')
        await v.play()
        await ended
        expect(v.ended && !v.error,'playback '+i)
        rows.push('ended '+i)
        if(i===0){
          const p=ready('seeked')
          v.currentTime=72.1/36
          await p
        }
      }
    }
    expect(document.body.scrollWidth<=window.innerWidth,'overflow')
    return JSON.stringify(rows)
    """
    @MainActor func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        webView.callAsyncJavaScript(exercise, arguments: [:], in: nil, in: .page) { result in
            switch result {
            case .success(let values): print(values ?? "empty"); exit(0)
            case .failure(let error): print(error); exit(1)
            }
        }
    }
}
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
config.mediaTypesRequiringUserActionForPlayback = []
let web = WKWebView(frame: NSMakeRect(0,0,1200,850), configuration: config)
let window = NSWindow(contentRect: web.frame, styleMask: .borderless, backing: .buffered, defer: false)
window.ignoresMouseEvents = true
window.alphaValue = 0.001
window.contentView = web
window.orderBack(nil)
let delegate = ScreenCheck()
web.navigationDelegate = delegate
let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
web.loadFileURL(root.appendingPathComponent("research/340/watch.html"), allowingReadAccessTo: root)
let progress = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { _ in
    web.evaluateJavaScript("(()=>{const m=document.querySelector('video');return [m.currentSrc.split('/').pop(),m.readyState,m.paused,m.seeking,m.currentTime,m.ended]})()") { result, error in
        if let value = result {print(value)}
    }
}
DispatchQueue.main.asyncAfter(deadline: .now()+36) { print("Timed out"); exit(3) }
app.run()
