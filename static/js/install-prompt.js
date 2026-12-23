/* =============== PWA 安装引导（独立模块） =============== */
(function () {
    // v2：横幅改版（APK 直下载）后重置历史"已关闭"记录，让被旧版关掉的用户重新看到
    var LS_DISMISS = 'whu_walker:install_dismissed_at_v2';
    var deferredPrompt = null;
    var banner = null, btn = null, sub = null;

    // 已在安卓壳应用（WebView UA 带 WHUWalkerApp）内：无需引导安装，整个模块关闭
    if (/WHUWalkerApp\//.test(navigator.userAgent)) return;

    function isStandalone() {
        return (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches)
            || window.navigator.standalone === true;
    }
    function isIos() {
        return /iphone|ipad|ipod/i.test(navigator.userAgent)
            || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
    }
    function isWeChat() {
        return /MicroMessenger/i.test(navigator.userAgent);
    }
    function recentlyDismissed() {
        try {
            var t = parseInt(localStorage.getItem(LS_DISMISS) || '0', 10);
            return t && (Date.now() - t < 30 * 24 * 3600 * 1000); // 30 天内不再打扰
        } catch (e) { return false; }
    }
    function showBanner(text) {
        if (isStandalone() || recentlyDismissed() || !banner) return;
        if (text && sub) sub.textContent = text;
        banner.hidden = false;
    }
    function hideBanner(persist) {
        if (banner) banner.hidden = true;
        if (persist) {
            try { localStorage.setItem(LS_DISMISS, String(Date.now())); } catch (e) {}
        }
    }

    document.addEventListener('DOMContentLoaded', function () {
        banner = document.getElementById('install-banner');
        btn = document.getElementById('install-btn');
        sub = document.getElementById('install-banner-sub');
        if (!banner) return;

        document.getElementById('install-dismiss').addEventListener('click', function () {
            hideBanner(true);
        });
        btn.addEventListener('click', function () {
            if (deferredPrompt) {
                // Chrome / Edge / Android 浏览器：原生安装弹窗
                deferredPrompt.prompt();
                deferredPrompt.userChoice.then(function () {
                    deferredPrompt = null;
                    hideBanner(true);
                });
            } else if (isWeChat()) {
                // 微信内：引导跳转系统浏览器
                if (sub) sub.textContent = '点右上角「⋯」→「在浏览器打开」→ 再添加到桌面';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(true); }, { once: true });
            } else if (isIos()) {
                // iOS Safari 无原生弹窗：展开文字步骤
                if (sub) sub.textContent = '点底部分享图标「□↑」→ 选「添加到主屏幕」';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(true); }, { once: true });
            } else {
                // QQ/夸克/UC 等：无安装事件 → 按钮直接下载 APK 安装包
                window.location.href = '/app/whu-walker.apk';
                if (sub) sub.textContent = '已开始下载，完成后在通知栏点开即可安装';
                btn.textContent = '知道了';
                btn.addEventListener('click', function () { hideBanner(false); }, { once: true });
            }
        });

        // Android / Chrome / Edge：捕获系统安装事件
        window.addEventListener('beforeinstallprompt', function (e) {
            e.preventDefault();
            deferredPrompt = e;
            // 延迟一会儿，避免首屏就弹
            setTimeout(function () { showBanner(); }, 2500);
        });
        window.addEventListener('appinstalled', function () { hideBanner(true); });

        // 微信内：beforeinstallprompt 不触发，主动展示引导横幅
        if (isWeChat() && !isStandalone()) {
            setTimeout(function () {
                showBanner('微信不支持直接安装，点右上角「⋯」→ 在浏览器打开');
                if (btn) btn.textContent = '知道了';
            }, 3000);
        }

        // iOS Safari：手动引导（仅非 standalone 且首次）
        if (isIos() && !isStandalone() && !isWeChat()) {
            setTimeout(function () {
                showBanner('点底部分享图标「□↑」→「添加到主屏幕」');
            }, 3000);
        }

        // 安卓非 Chromium 浏览器（QQ/夸克/UC/华为/小米等）：无 PWA 安装能力，
        // 横幅直接提供 APK 下载入口（任何浏览器都能下载安装）
        if (!isIos() && !isWeChat() && !isStandalone()) {
            setTimeout(function () {
                if (deferredPrompt || isStandalone()) return;  // Chromium 内核已捕获安装事件
                var ua = navigator.userAgent;
                var isChromium = /Chrome\/|Edg\//.test(ua)
                    && !/QQBrowser|Quark|UCBrowser|HuaweiBrowser|HeyTapBrowser|VivoBrowser|MiuiBrowser|XiaoMi|OppoBrowser|baiduboxapp|BIDUBrowser/i.test(ua);
                if (!isChromium) {
                    var t = document.querySelector('.install-banner__title');
                    if (t) t.textContent = '下载珞珈智行 APP';
                    showBanner('安卓安装包仅 49KB · 下载后点开安装，无需应用商店');
                    if (btn) btn.textContent = '下载 APP';
                }
            }, 3500);
        }
    });
})();
