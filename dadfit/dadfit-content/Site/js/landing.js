// Shared by pages that use the lp-nav header.
(function () {
    var toggler = document.getElementById('lp-toggler');
    var drawer = document.getElementById('lp-drawer');

    function setOpen(open) {
        drawer.classList.toggle('open', open);
        toggler.classList.toggle('open', open);
        toggler.setAttribute('aria-expanded', String(open));
    }

    if (toggler && drawer) {
        toggler.addEventListener('click', function () {
            setOpen(!drawer.classList.contains('open'));
        });
        drawer.addEventListener('click', function (e) {
            if (e.target.closest('a')) setOpen(false);
        });
    }

    // Mobile "Book" bar: shown after the hero, hidden while the form is on screen.
    var sticky = document.getElementById('lp-sticky');
    var hero = document.getElementById('home');
    var book = document.getElementById('book');
    if (sticky && hero && book && 'IntersectionObserver' in window) {
        var visible = { home: true, book: false };
        var io = new IntersectionObserver(function (entries) {
            entries.forEach(function (en) { visible[en.target.id] = en.isIntersecting; });
            sticky.classList.toggle('show', !visible.home && !visible.book);
        });
        io.observe(hero);
        io.observe(book);
    }
})();
