function h = patternline(ax, x, y, dashes, color, lw, varargin)

xl = ax.XLim; yl = ax.YLim;
u = ax.Units; ax.Units = 'points'; pos = ax.Position; ax.Units = u;
Wpt = pos(3); Hpt = pos(4);
[x, y] = clipBand(x(:), y(:), [yl(1) - 0.1*diff(yl), yl(2) + 0.1*diff(yl)]);
if isempty(dashes)
    h = plot(ax, x, y, '-', 'Color', color, 'LineWidth', lw, varargin{:});
    return
end
seg = dashes(:)'*lw; period = sum(seg); offs = [0 cumsum(seg)];
px = (x - xl(1))/diff(xl)*Wpt; py = (y - yl(1))/diff(yl)*Hpt;
X = []; Y = [];
brk = [0; find(isnan(px)); numel(px)+1];
for b = 1:numel(brk)-1
    idx = brk(b)+1:brk(b+1)-1;
    if numel(idx) < 2, continue; end
    qx = px(idx); qy = py(idx);
    s = [0; cumsum(hypot(diff(qx), diff(qy)))];
    [s, iu] = unique(s); qx = qx(iu); qy = qy(iu);
    L = s(end);
    k = 0;
    while k*period < L
        for j = 1:2:numel(seg)
            a = k*period + offs(j);
            if a >= L, break; end
            e = min(a + seg(j), L);
            ss = [a; s(s > a & s < e); e];
            X = [X; interp1(s, qx, ss); NaN];
            Y = [Y; interp1(s, qy, ss); NaN];
        end
        k = k + 1;
    end
end
X = xl(1) + X/Wpt*diff(xl); Y = yl(1) + Y/Hpt*diff(yl);
h = plot(ax, X, Y, '-', 'Color', color, 'LineWidth', lw, varargin{:});
end


function [xo, yo] = clipBand(x, y, band)
inside = y >= band(1) & y <= band(2);
xo = []; yo = [];
for i = 1:numel(x)
    if inside(i)
        if i > 1 && ~inside(i-1)
            yb = band(1 + (y(i-1) > band(2)));
            t = (yb - y(i-1))/(y(i) - y(i-1));
            xo(end+1, 1) = x(i-1) + t*(x(i) - x(i-1)); yo(end+1, 1) = yb;
        end
        xo(end+1, 1) = x(i); yo(end+1, 1) = y(i);
    elseif i > 1 && inside(i-1)
        yb = band(1 + (y(i) > band(2)));
        t = (yb - y(i-1))/(y(i) - y(i-1));
        xo(end+1, 1) = x(i-1) + t*(x(i) - x(i-1)); yo(end+1, 1) = yb;
        xo(end+1, 1) = NaN; yo(end+1, 1) = NaN;
    end
end
end
