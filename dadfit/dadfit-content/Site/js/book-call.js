// "Book a free call" form. Sends a lead to Zoho CRM.
(function () {
    // To switch to a calendar (Zoho Bookings, Cal.com, Calendly), paste its https link here.
    // Every "Book" button on the pages that load this file will then open it,
    // and the form is replaced by a button.
    var BOOKING_URL = '';

    var form = document.getElementById('callForm');

    if (BOOKING_URL) {
        document.querySelectorAll('.js-book').forEach(function (a) { a.href = BOOKING_URL; });
        if (form) {
            var link = document.createElement('a');
            link.href = BOOKING_URL;
            link.className = 'lp-cta-btn';
            link.textContent = 'Pick a time for your free call';
            form.replaceWith(link);
        }
        return;
    }
    if (!form) return;

    var $ = function (id) { return document.getElementById(id); };
    var params = new URLSearchParams(location.search);

    // Storage can be blocked (private mode, in-app browsers), so never rely on it.
    function load(key) {
        try { return JSON.parse(sessionStorage.getItem(key)) || {}; } catch (e) { return {}; }
    }

    // Details from the assessment, if they came from there
    var lead = load('dadfitLead');
    if (lead.name) $('cf-name').value = lead.name;
    if (lead.email) $('cf-email').value = lead.email;
    if (lead.phone) $('cf-phone').value = lead.phone;
    if (lead.goal) {
        $('cf-goal').value = lead.goal;
        if ($('cf-goal').selectedIndex < 0) $('cf-goal').selectedIndex = 0;
    }

    // Which ad, post or site sent them here
    var UTM = ['utm_source', 'utm_medium', 'utm_campaign', 'utm_content', 'utm_term'];
    var source = load('dadfitSource');
    if (params.get('utm_source') || !source.set) {
        source = { set: true, ref: document.referrer.indexOf(location.origin) === 0 ? '' : document.referrer };
        UTM.forEach(function (k) { if (params.get(k)) source[k] = params.get(k).slice(0, 100); });
        try { sessionStorage.setItem('dadfitSource', JSON.stringify(source)); } catch (e) { /* ignore */ }
    }

    // Must match the "How did you hear" choices in Zoho CRM
    function sourceOption() {
        var s = ((source.utm_source || '') + ' ' + (source.ref || '')).toLowerCase();
        if (/instagram|\big\b/.test(s)) return 'Instagram';
        if (/facebook|\bfb\b|meta/.test(s)) return 'Facebook';
        if (/youtube|youtu\.be/.test(s)) return 'YouTube';
        if (/chatgpt|openai|claude|perplexity|gemini|copilot/.test(s)) return 'AI Suggested';
        if (/google/.test(s)) return 'Google Search';
        return 'Others';
    }

    // Returns the number to send, or '' if it is not valid
    function cleanPhone(raw) {
        var digits = raw.replace(/\D/g, '');
        if (raw.trim().charAt(0) === '+' && digits.indexOf('91') !== 0) {
            return digits.length >= 8 && digits.length <= 15 ? '+' + digits : '';
        }
        if (digits.length === 12 && digits.indexOf('91') === 0) digits = digits.slice(2);
        if (digits.length === 11 && digits.charAt(0) === '0') digits = digits.slice(1);
        return /^[6-9]\d{9}$/.test(digits) ? digits : '';
    }

    var checks = {
        'cf-name': function (v) { return v.trim() !== ''; },
        'cf-phone': function (v) { return cleanPhone(v) !== ''; },
        'cf-email': function (v) { return /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(v.trim()); },
        'cf-goal': function (v) { return v !== '-None-'; },
        'cf-time': function (v) { return v !== '-None-'; }
    };

    function check(id) {
        var el = $(id);
        var ok = checks[id](el.value);
        el.closest('.cf-field').classList.toggle('bad', !ok);
        el.setAttribute('aria-invalid', String(!ok));
        return ok;
    }

    Object.keys(checks).forEach(function (id) {
        $(id).addEventListener('change', function () { check(id); });
    });

    form.addEventListener('submit', function (e) {
        var bad = Object.keys(checks).filter(function (id) { return !check(id); });
        if (bad.length) {
            e.preventDefault();
            $(bad[0]).focus();
            return;
        }

        $('cf-phone').value = cleanPhone($('cf-phone').value);
        $('cf-email').value = $('cf-email').value.trim();
        $('cf-source').value = sourceOption();

        var lines = ['FREE CALL REQUEST', 'Best time: ' + $('cf-time').value];
        if ($('cf-note').value.trim()) lines.push('Note: ' + $('cf-note').value.trim());
        if (lead.score !== undefined) lines.push('Assessment score: ' + lead.score + '/10');
        if (lead.obstacle) lines.push('What stopped them before: ' + lead.obstacle);
        UTM.forEach(function (k) { if (source[k]) lines.push(k + ': ' + source[k]); });
        if (source.ref) lines.push('Came from: ' + source.ref.slice(0, 200));
        $('cf-message').value = lines.join('\n');

        var btn = form.querySelector('.cf-submit');
        btn.disabled = true;
        btn.textContent = 'Sending...';
    });

    // If they come back with the browser's back button, make the form usable again
    window.addEventListener('pageshow', function () {
        var btn = form.querySelector('.cf-submit');
        btn.disabled = false;
        btn.textContent = 'Book my free call';
    });
})();
