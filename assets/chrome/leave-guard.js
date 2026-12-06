// The leave guard chrome-use runs before any page script in a page the product drives: only the
// page's cancellation of its own departure is dropped — its leaving handlers still run, everything
// they do besides cancelling still happens, and the navigation completes. Creating the
// confirmation would activate the tab and raise Chrome before the automation side could answer.
//
// It touches the leaving event alone: anything a page can observe here is a way to be detected.
(() => {
  'use strict';

  const drop = () => {};

  // A leaving listener arms the confirmation through `preventDefault()` or a non-empty
  // `returnValue`. Shadowing both on the event's own instance keeps the page's writes readable to
  // the page and leaves every other event untouched.
  addEventListener(
    'beforeunload',
    (event) => {
      try {
        Object.defineProperty(event, 'preventDefault', {
          value: drop,
          configurable: true,
          writable: true,
        });
        Object.defineProperty(event, 'returnValue', {
          value: '',
          configurable: true,
          writable: true,
        });
      } catch {}
    },
    true,
  );

  // A string returned from the window's leaving property arms the confirmation past every
  // page-visible setter, so the installed handler is wrapped instead: it runs as the page wrote it
  // and its returned string is dropped. Reading the property still yields the page's own function.
  let holder = window;
  let descriptor = null;
  while (holder && !descriptor) {
    descriptor = Object.getOwnPropertyDescriptor(holder, 'onbeforeunload');
    if (!descriptor) holder = Object.getPrototypeOf(holder);
  }
  if (!descriptor || typeof descriptor.get !== 'function' || typeof descriptor.set !== 'function') {
    return;
  }
  const read = () => descriptor.get.call(window);
  const write = (handler) => descriptor.set.call(window, handler);
  let page = null;
  let wrapper = null;
  const wrap = () => {
    if (!wrapper) {
      wrapper = function (event) {
        if (page) page.call(this, event);
      };
    }
    write(wrapper);
  };
  const adopt = () => {
    const current = read();
    if (typeof current === 'function' && current !== wrapper) {
      page = current;
      wrap();
    }
  };
  Object.defineProperty(holder, 'onbeforeunload', {
    configurable: true,
    enumerable: descriptor.enumerable,
    get() {
      const current = read();
      return current === wrapper ? page : current;
    },
    set(handler) {
      page = typeof handler === 'function' ? handler : null;
      if (page) wrap();
      else write(null);
    },
  });

  // The body's leaving property is the window's, reflected: it forwards both ways, so the two
  // spellings stay one handler. A content attribute is installed past that setter and produces no
  // attribute mutation of its own (the parser sets it before the body enters the document), so
  // whatever is installed is adopted now, when the body arrives, and on any later change.
  if (typeof HTMLBodyElement === 'function') {
    const body = Object.getOwnPropertyDescriptor(HTMLBodyElement.prototype, 'onbeforeunload');
    if (body) {
      Object.defineProperty(HTMLBodyElement.prototype, 'onbeforeunload', {
        configurable: true,
        enumerable: body.enumerable,
        get() {
          return window.onbeforeunload;
        },
        set(handler) {
          window.onbeforeunload = handler;
        },
      });
    }
  }
  adopt();
  new MutationObserver((records) => {
    for (const record of records) {
      if (record.attributeName === 'onbeforeunload') return adopt();
      for (const node of record.addedNodes) if (node === document.body) return adopt();
    }
  }).observe(document, {
    attributes: true,
    childList: true,
    subtree: true,
    attributeFilter: ['onbeforeunload'],
  });
})();
